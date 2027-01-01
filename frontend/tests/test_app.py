
import runpy
import sys
from contextlib import nullcontext
from io import BytesIO
from unittest.mock import MagicMock

import pytest
import requests


class FakeImage:
    def convert(self, mode):
        return self

    def copy(self):
        return FakeImage()

    def thumbnail(self, size):
        pass


class FakeSessionState(dict):
    def __getattr__(self, name):
        return self.get(name)

    def __setattr__(self, name, value):
        self[name] = value


def run_frontend(
    monkeypatch,
    uploaded_file=None,
    button_clicked=False,
    post_side_effect=None,
    api_response=None,
):
    st = MagicMock()
    st.file_uploader.return_value = uploaded_file
    st.button.return_value = button_clicked
    st.spinner.side_effect = lambda message: nullcontext()
    st.container.return_value = nullcontext()
    st.columns.side_effect = lambda *args, **kwargs: [
        MagicMock(), MagicMock()
    ]

    st.session_state = FakeSessionState()

    monkeypatch.setitem(sys.modules, "streamlit", st)
    monkeypatch.setattr("PIL.Image.open", lambda file: FakeImage())
    monkeypatch.setenv("API_URL", "http://test-api/predict")

    if post_side_effect is not None:
        monkeypatch.setattr(
            requests, "post", post_side_effect
        )
    elif api_response is not None:
        monkeypatch.setattr(
            requests, "post", lambda *args, **kwargs: api_response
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
    st.caption.assert_called_once()


def test_image_uploaded_without_classification(monkeypatch):
    st = run_frontend(
        monkeypatch,
        uploaded_file=make_uploaded_file(),
        button_clicked=False,
    )

    st.image.assert_called_once()
    st.button.assert_called_once_with(
        "Classify waste", width="stretch"
    )


def test_successful_classification(monkeypatch):
    response = MagicMock()
    response.json.return_value = {
        "predicted_class": "plastic",
        "confidence": 0.90,
        "instruction": "Recycle this plastic item.",
    }

    st = run_frontend(
        monkeypatch,
        uploaded_file=make_uploaded_file(),
        button_clicked=True,
        api_response=response,
    )

    response.raise_for_status.assert_called_once()
    st.image.assert_called_once()
    st.markdown.assert_called()


def test_api_connection_error(monkeypatch):
    def raise_connection_error(*args, **kwargs):
        raise requests.exceptions.ConnectionError(
            "Connection refused"
        )

    st = run_frontend(
        monkeypatch,
        uploaded_file=make_uploaded_file(),
        button_clicked=True,
        post_side_effect=raise_connection_error,
    )

    st.error.assert_called_once_with(
        "Can't reach the AI server. Check that the backend is running."
    )


def test_api_request_error(monkeypatch):
    def raise_http_error(*args, **kwargs):
        raise requests.exceptions.HTTPError("500 Server Error")

    st = run_frontend(
        monkeypatch,
        uploaded_file=make_uploaded_file(),
        button_clicked=True,
        post_side_effect=raise_http_error,
    )

    st.error.assert_called_once_with(
        "API error: 500 Server Error"
    )


def test_api_timeout(monkeypatch):
    def raise_timeout(*args, **kwargs):
        raise requests.exceptions.Timeout("Request timed out")

    st = run_frontend(
        monkeypatch,
        uploaded_file=make_uploaded_file(),
        button_clicked=True,
        post_side_effect=raise_timeout,
    )

    st.error.assert_called_once_with(
        "The request timed out. Please try again."
    )


def test_invalid_api_response(monkeypatch):
    response = MagicMock()
    response.json.return_value = {
        "predicted_class": "plastic"
    }

    st = run_frontend(
        monkeypatch,
        uploaded_file=make_uploaded_file(),
        button_clicked=True,
        api_response=response,
    )

    st.error.assert_called_once_with(
        "The API returned an unexpected response."
    )
