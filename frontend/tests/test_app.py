
import runpy
import sys
from contextlib import nullcontext
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests


class FakeImage:
    def convert(self, mode):
        return self


def run_frontend(monkeypatch, uploaded_file=None, button_clicked=False,
                 post_side_effect=None):
    st = MagicMock()
    st.file_uploader.return_value = uploaded_file
    st.button.return_value = button_clicked
    st.spinner.side_effect = lambda message: nullcontext()

    monkeypatch.setitem(sys.modules, "streamlit", st)
    monkeypatch.setattr("PIL.Image.open", lambda file: FakeImage())
    monkeypatch.setenv("API_URL", "http://test-api/predict")

    if post_side_effect is not None:
        monkeypatch.setattr(
            requests, "post", post_side_effect
        )

    runpy.run_path("frontend/app.py")
    return st


def make_uploaded_file():
    file = BytesIO(b"fake image content")
    file.name = "test.jpg"
    file.type = "image/jpeg"
    return file


def test_no_image_uploaded(monkeypatch):
    st = run_frontend(monkeypatch)

    st.file_uploader.assert_called_once()
    st.image.assert_not_called()
    st.success.assert_not_called()


def test_image_uploaded_without_classification(monkeypatch):
    st = run_frontend(
        monkeypatch,
        uploaded_file=make_uploaded_file(),
        button_clicked=False
    )

    st.image.assert_called_once()
    st.success.assert_not_called()


def test_successful_classification(monkeypatch):
    response = MagicMock()
    response.json.return_value = {
        "predicted_class": "plastic",
        "confidence": 0.90,
        "instruction": "Recycle this plastic item."
    }

    st = run_frontend(
        monkeypatch,
        uploaded_file=make_uploaded_file(),
        button_clicked=True,
        post_side_effect=lambda *args, **kwargs: response
    )

    response.raise_for_status.assert_called_once()
    st.success.assert_called_once_with("Predicted class: plastic")
    st.metric.assert_called_once_with("Confidence", "90.00%")
    st.info.assert_called_once_with("Recycle this plastic item.")



def test_api_connection_error(monkeypatch):
    def raise_connection_error(*args, **kwargs):
        raise requests.exceptions.ConnectionError("Connection refused")

    st = run_frontend(
        monkeypatch,
        uploaded_file=make_uploaded_file(),
        button_clicked=True,
        post_side_effect=raise_connection_error
    )

    st.error.assert_called_once_with(
        "Cannot connect to the FastAPI server. Please start it first."
    )


def test_api_request_error(monkeypatch):
    def raise_http_error(*args, **kwargs):
        raise requests.exceptions.HTTPError("500 Server Error")

    st = run_frontend(
        monkeypatch,
        uploaded_file=make_uploaded_file(),
        button_clicked=True,
        post_side_effect=raise_http_error
    )

    st.error.assert_called_once_with("API error: 500 Server Error")
