//! OpenAI-compatible HTTP/SSE server (`POST /v1/chat/completions`) with custom
//! `num_loops` (1..=4) and `speculative` parameters.
//!
//! Requests are serialized through a mutex (one runner state). Streaming
//! responses are SSE-formatted; generation completes before the body is sent
//! (simple, correct chunking rather than token-latency streaming).

use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    body::Body,
    extract::State,
    http::{header, StatusCode},
    response::Response,
    routing::post,
    Json, Router,
};
use dory_core::{Dory2Model, Dory2Runner};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

use crate::generate::{format_chat_prompt, generate_greedy, generate_speculative};

/// Shared server state.
pub struct ServerState {
    pub main: Mutex<Dory2Runner>,
    pub scratch: Mutex<Dory2Runner>,
    pub tokenizer: tokenizers::Tokenizer,
}

impl ServerState {
    pub fn new(
        model: Arc<Dory2Model>,
        tokenizer: tokenizers::Tokenizer,
        max_seq: usize,
    ) -> Result<Self, crate::model::CliError> {
        let main = Dory2Runner::new_shared(model.clone(), max_seq)?;
        let scratch = Dory2Runner::new_shared(model, max_seq)?;
        Ok(Self {
            main: Mutex::new(main),
            scratch: Mutex::new(scratch),
            tokenizer,
        })
    }
}

#[derive(Debug, Deserialize)]
pub struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    messages: Vec<ChatMessage>,
    /// custom loop count 1..=4 (default 4)
    num_loops: Option<usize>,
    /// enable self-speculative draft/verify
    speculative: Option<bool>,
    stream: Option<bool>,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    /// draft tokens per speculative step (default 4)
    gamma: Option<usize>,
}

#[derive(Debug, Serialize)]
struct ChatCompletionResponse {
    id: String,
    object: String,
    created: u64,
    model: String,
    choices: Vec<ChoiceResponse>,
}

#[derive(Debug, Serialize)]
struct ChoiceResponse {
    index: usize,
    message: MessageResponse,
    finish_reason: String,
}

#[derive(Debug, Serialize)]
struct MessageResponse {
    role: String,
    content: String,
}

fn error_response(status: StatusCode, message: String) -> Response {
    let body = Json(serde_json::json!({ "error": { "message": message } }));
    (status, body).into_response()
}

use axum::response::IntoResponse;

/// POST /v1/chat/completions
async fn chat_completions(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ChatRequest>,
) -> Response {
    let loops = req.num_loops.unwrap_or(4);
    if !(1..=4).contains(&loops) {
        return error_response(
            StatusCode::BAD_REQUEST,
            format!("num_loops must be in 1..=4, got {loops}"),
        );
    }
    if req.messages.is_empty() {
        return error_response(StatusCode::BAD_REQUEST, "messages must be non-empty".into());
    }
    let max_tokens = req.max_tokens.unwrap_or(256).min(4096);
    let temperature = req.temperature.unwrap_or(0.0);
    let speculative = req.speculative.unwrap_or(false);
    let stream = req.stream.unwrap_or(false);
    let gamma = req.gamma.unwrap_or(4);

    let prompt = format_chat_prompt(
        &req.messages
            .iter()
            .map(|m| (m.role.clone(), m.content.clone()))
            .collect::<Vec<_>>(),
    );
    let encoding = match state.tokenizer.encode(prompt, false) {
        Ok(e) => e,
        Err(e) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("tokenize failed: {e}"),
            )
        }
    };
    let prompt_ids: Vec<u32> = encoding.get_ids().to_vec();
    if prompt_ids.is_empty() {
        return error_response(StatusCode::BAD_REQUEST, "empty prompt".into());
    }

    let mut main = state.main.lock().await;
    let mut scratch = state.scratch.lock().await;
    let result = if speculative {
        generate_speculative(
            &mut main,
            &mut scratch,
            &state.tokenizer,
            &prompt_ids,
            loops,
            gamma,
            max_tokens,
        )
    } else {
        generate_greedy(
            &mut main,
            &state.tokenizer,
            &prompt_ids,
            loops,
            max_tokens,
            temperature,
        )
    };
    drop(scratch);
    drop(main);

    let outcome = match result {
        Ok(o) => o,
        Err(e) => return error_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    if stream {
        // SSE: one data event per token plus [DONE]
        let mut events = Vec::new();
        for tok in &outcome.tokens {
            let chunk = state
                .tokenizer
                .decode(std::slice::from_ref(tok), true)
                .unwrap_or_default();
            let payload = serde_json::json!({
                "id": "chatcmpl-dory",
                "object": "chat.completion.chunk",
                "created": created,
                "model": "dory2",
                "choices": [{ "index": 0, "delta": { "content": chunk } }],
            });
            events.push(Ok::<String, Infallible>(format!("data: {payload}\n\n")));
        }
        events.push(Ok("data: [DONE]\n\n".to_string()));
        let body = Body::from_stream(futures_util::stream::iter(events));
        return match Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .body(body)
        {
            Ok(r) => r,
            Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "sse".into()),
        };
    }

    let response = ChatCompletionResponse {
        id: "chatcmpl-dory".into(),
        object: "chat.completion".into(),
        created,
        model: "dory2".into(),
        choices: vec![ChoiceResponse {
            index: 0,
            message: MessageResponse {
                role: "assistant".into(),
                content: outcome.text,
            },
            finish_reason: "stop".into(),
        }],
    };
    Json(response).into_response()
}

/// Build the Axum router.
pub fn router(state: Arc<ServerState>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/health", axum::routing::get(|| async { "ok" }))
        .with_state(state)
}

/// Serve until shutdown.
pub async fn serve(state: Arc<ServerState>, host: &str, port: u16) -> Result<(), String> {
    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .map_err(|e| format!("bind {addr}: {e}"))?;
    eprintln!("dory server listening on http://{addr}");
    axum::serve(listener, router(state))
        .await
        .map_err(|e| e.to_string())
}
