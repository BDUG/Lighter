//! OpenAI-compatible single-model native CPU host.
use candlelighter::model_host::{serve, ChatTemplate, HostConfig};
use candlelighter::native::{HuggingFaceArtifacts, HuggingFaceBackend};
use candlelighter::native::{NativeModel, NativeResult};
use candlelighter::native_advanced::{QuantizationConfig, QuantizationType};
use candlelighter::{NativeLfm3, NativeLlama};

enum HostedModel {
    Llama(NativeLlama),
    Lfm3(NativeLfm3),
}
impl NativeModel for HostedModel {
    fn forward(&mut self, id: &str, tokens: &[u32], position: usize) -> NativeResult<Vec<f32>> {
        match self {
            Self::Llama(m) => m.forward(id, tokens, position),
            Self::Lfm3(m) => m.forward(id, tokens, position),
        }
    }
    fn remove_sequence(&mut self, id: &str) {
        match self {
            Self::Llama(m) => m.remove_sequence(id),
            Self::Lfm3(m) => m.remove_sequence(id),
        }
    }
}
use clap::Parser;
use std::net::SocketAddr;

#[derive(Parser)]
#[command(
    name = "lighter-serve",
    about = "Host a native model through OpenAI-compatible HTTP endpoints"
)]
struct Args {
    /// Local snapshot directory or Hugging Face repository ID.
    #[arg(long)]
    model: String,
    /// Pin a Hugging Face model to a revision (prefer an immutable commit SHA).
    #[arg(long)]
    revision: Option<String>,
    /// Public API model name. Defaults to the model argument.
    #[arg(long)]
    served_model_name: Option<String>,
    #[arg(long, default_value = "127.0.0.1:8000")]
    bind: SocketAddr,
    /// Explicit chat formatting; chat endpoint is disabled unless specified.
    #[arg(long, value_parser = ["chatml", "llama3", "lfm3"])]
    chat_template: Option<String>,
    #[arg(long, value_parser = ["int8", "int4"])]
    quantization: Option<String>,
    #[arg(long, default_value_t = 4)]
    max_batch_size: usize,
    #[arg(long, default_value_t = 64)]
    max_pending_requests: usize,
    #[arg(long, default_value_t = 4096)]
    max_input_tokens: usize,
    #[arg(long, default_value_t = 512)]
    max_tokens: usize,
    #[arg(long, default_value_t = 300)]
    request_timeout_seconds: u64,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let mut config = HostConfig {
        model_name: args.served_model_name.unwrap_or_else(|| args.model.clone()),
        batch_size: args.max_batch_size,
        max_pending_requests: args.max_pending_requests,
        max_input_tokens: args.max_input_tokens,
        max_output_tokens: args.max_tokens,
        request_timeout: std::time::Duration::from_secs(args.request_timeout_seconds),
        api_key: std::env::var("LIGHTER_API_KEY").ok(),
        chat_template: args.chat_template.map(|v| {
            if v == "chatml" {
                ChatTemplate::ChatMl
            } else if v == "lfm3" {
                ChatTemplate::Lfm3
            } else {
                ChatTemplate::Llama3
            }
        }),
        ..Default::default()
    };
    config.validate()?;
    eprintln!("loading model...");
    let artifacts = if std::path::Path::new(&args.model).is_dir() {
        if args.revision.is_some() {
            return Err(
                "--revision applies to Hugging Face repositories, not local directories".into(),
            );
        }
        HuggingFaceArtifacts::from_dir(&args.model)?
    } else {
        HuggingFaceArtifacts::from_hub(
            &args.model,
            args.revision.as_deref(),
            std::env::var("HF_TOKEN").ok(),
        )?
    };
    config.max_context_tokens = artifacts.config.max_position_embeddings;
    let eos = artifacts.config.eos_token_ids();
    let model = if artifacts.config.model_type == "lfm3" {
        if args.quantization.is_some() {
            return Err("LFM3 quantized loading is not supported yet".into());
        }
        HostedModel::Lfm3(NativeLfm3::load(&artifacts)?)
    } else if let Some(mode) = args.quantization {
        HostedModel::Llama(NativeLlama::load_quantized(
            &artifacts,
            QuantizationConfig {
                dtype: if mode == "int8" {
                    QuantizationType::Int8
                } else {
                    QuantizationType::Int4
                },
                group_size: 64,
            },
        )?)
    } else {
        HostedModel::Llama(NativeLlama::load(&artifacts)?)
    };
    let backend = HuggingFaceBackend::new(model, &artifacts)?;
    let listener = tokio::net::TcpListener::bind(args.bind).await?;
    eprintln!("model loaded; listening on {}", listener.local_addr()?);
    serve(listener, backend, eos, config).await?;
    Ok(())
}

#[cfg(test)]
mod cli_tests {
    use super::*;
    #[test]
    fn revision_and_explicit_lfm3_template_are_accepted() {
        let args = Args::try_parse_from([
            "lighter-serve",
            "--model",
            "LiquidAI/LFM3-1.7B",
            "--revision",
            "1da06bec6a819da10b54c67e5c90972b46d81871",
            "--chat-template",
            "lfm3",
        ])
        .unwrap();
        assert_eq!(
            args.revision.as_deref(),
            Some("1da06bec6a819da10b54c67e5c90972b46d81871")
        );
        assert_eq!(args.chat_template.as_deref(), Some("lfm3"));
    }
}
