"""Klient OpenAI-compatible i wysyłka chat — jedna implementacja dla notebooka i CLI."""

from __future__ import annotations

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from plat.config import RunConfigModel
from plat.models import ChatCompletionResultModel


def make_openai_client(config: RunConfigModel) -> OpenAI:
    return OpenAI(
        base_url=config.api_base_url,
        api_key=config.openai_api_key,
        timeout=config.timeout_seconds,
        max_retries=0,
    )


def check_model_on_endpoint(client: OpenAI, model_name: str) -> None:
    """Szybka walidacja: czy wybrany model jest na liście endpointu."""
    models = client.models.list()
    model_ids = [m.id for m in models.data]
    print(f"[API] Dostępne modele: {len(model_ids)}")
    if model_ids:
        print(f"[API] Pierwszy model: {model_ids[0]}")
    if model_name not in model_ids:
        raise ValueError(
            f"MODEL_NAME='{model_name}' nie istnieje na endpointzie. Dostępne: {model_ids}"
        )


def send_chat_request(
    client: OpenAI,
    *,
    model_name: str,
    prompt: str,
    config: RunConfigModel,
) -> ChatCompletionResultModel:
    try:
        completion = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
        )
        choice = completion.choices[0]
        message = choice.message
        text = message.content if message.content else ""
        return ChatCompletionResultModel(
            response_text=text,
            finish_reason=choice.finish_reason,
            api_error=None,
        )
    except APITimeoutError:
        print("  [API] TIMEOUT")
        return ChatCompletionResultModel(None, None, "timeout")
    except APIConnectionError as e:
        print(f"  [API] CONNECTION ERROR: {e}")
        return ChatCompletionResultModel(None, None, f"connection_error: {e!s}")
    except APIStatusError as e:
        print(f"  [API] STATUS ERROR: {e.status_code} - {e.message}")
        return ChatCompletionResultModel(
            None,
            None,
            f"http_error_{e.status_code}: {str(e)[:200]}",
        )
    except Exception as e:
        print(f"  [API] UNEXPECTED ERROR: {e}")
        return ChatCompletionResultModel(
            None,
            None,
            f"unexpected_error: {str(e)[:200]}",
        )
