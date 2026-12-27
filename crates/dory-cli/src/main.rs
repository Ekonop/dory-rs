//! dory — CLI runner and OpenAI-compatible server for dory-rs.
//!
//! Examples:
//!   dory run --model-dir /models/dory2 --prompt "Hello" --loops 4
//!   dory run --model-id nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 \
//!       --prompt "Hello" --loops 4 --speculative
//!   dory serve --model-dir /models/dory2 --port 8000

mod generate;
mod model;
mod server;

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Args, Parser, Subcommand};
use dory_core::Dory2Runner;
use dory_loader::LoadOptions;

use crate::generate::{generate_greedy, generate_speculative};
use crate::model::{load_hub, load_local, CliError, LoadedModel};

#[derive(Parser)]
#[command(name = "dory", version, about = "Dory2.0 inference runtime (dory-rs)")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run interactive generation from the command line
    Run(RunArgs),
    /// Serve an OpenAI-compatible HTTP/SSE API
    Serve(ServeArgs),
}

#[derive(Args)]
struct ModelArgs {
    /// local model directory (config.json + safetensors + tokenizer.json)
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Hugging Face model id (downloads weights on first use)
    #[arg(long)]
    model_id: Option<String>,
    /// KV cache capacity in tokens (default: min(max_position_embeddings, 8192))
    #[arg(long)]
    max_seq: Option<usize>,
    /// quantize large linear weights to packed symmetric INT4 at load time
    #[arg(long)]
    int4: bool,
    /// INT4 quantization group size (default 128, must be a multiple of 8)
    #[arg(long, default_value_t = dory_core::DEFAULT_INT4_GROUP_SIZE)]
    group_size: usize,
}

#[derive(Args)]
struct RunArgs {
    #[command(flatten)]
    model: ModelArgs,
    /// prompt text
    #[arg(long)]
    prompt: String,
    /// recurrent loop count 1..=4 (default 4)
    #[arg(long, default_value_t = 4)]
    loops: usize,
    /// enable self-speculative draft/verify
    #[arg(long)]
    speculative: bool,
    /// draft tokens per speculative step (default 4)
    #[arg(long, default_value_t = 4)]
    gamma: usize,
    /// maximum new tokens (default 64)
    #[arg(long, default_value_t = 64)]
    max_tokens: usize,
    /// sampling temperature; 0 = greedy (default 0)
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,
}

#[derive(Args)]
struct ServeArgs {
    #[command(flatten)]
    model: ModelArgs,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8000)]
    port: u16,
}

fn load_model(args: &ModelArgs) -> Result<LoadedModel, CliError> {
    let opts = LoadOptions {
        int4: args.int4,
        group_size: args.group_size,
        ..LoadOptions::default()
    };
    match (&args.model_dir, &args.model_id) {
        (Some(dir), _) => load_local(dir, &opts),
        (None, Some(id)) => load_hub(id, &opts),
        (None, None) => Err(CliError::Message(
            "provide --model-dir or --model-id".into(),
        )),
    }
}

fn max_seq(loaded: &LoadedModel, requested: Option<usize>) -> usize {
    requested.unwrap_or_else(|| loaded.model.config.max_position_embeddings.min(8192))
}

fn encode_prompt(loaded: &LoadedModel, prompt: &str) -> Result<Vec<u32>, CliError> {
    let encoding = loaded
        .tokenizer
        .encode(prompt, true)
        .map_err(|e| CliError::Message(format!("tokenize failed: {e}")))?;
    Ok(encoding.get_ids().to_vec())
}

fn run(args: RunArgs) -> Result<(), CliError> {
    if !(1..=4).contains(&args.loops) {
        return Err(CliError::Message(format!(
            "--loops must be in 1..=4, got {}",
            args.loops
        )));
    }
    let loaded = load_model(&args.model)?;
    let ms = max_seq(&loaded, args.model.max_seq);
    let prompt_ids = encode_prompt(&loaded, &args.prompt)?;
    eprintln!(
        "loaded model: {} layers, vocab {}, seq cap {ms}",
        loaded.model.config.num_hidden_layers, loaded.model.config.vocab_size
    );

    let main = Dory2Runner::new_shared(loaded.model.clone(), ms)?;
    let mut main = main;
    if args.speculative {
        let scratch = Dory2Runner::new_shared(loaded.model.clone(), ms)?;
        let mut scratch = scratch;
        let outcome = generate_speculative(
            &mut main,
            &mut scratch,
            &loaded.tokenizer,
            &prompt_ids,
            args.loops,
            args.gamma,
            args.max_tokens,
        )?;
        print!("{}", outcome.text);
    } else {
        let outcome = generate_greedy(
            &mut main,
            &loaded.tokenizer,
            &prompt_ids,
            args.loops,
            args.max_tokens,
            args.temperature,
        )?;
        print!("{}", outcome.text);
    }
    println!();
    Ok(())
}

async fn serve(args: ServeArgs) -> Result<(), CliError> {
    let loaded = load_model(&args.model)?;
    let ms = max_seq(&loaded, args.model.max_seq);
    eprintln!(
        "loaded model: {} layers, vocab {}",
        loaded.model.config.num_hidden_layers, loaded.model.config.vocab_size
    );
    let state = Arc::new(server::ServerState::new(
        loaded.model.clone(),
        loaded.tokenizer,
        ms,
    )?);
    server::serve(state, &args.host, args.port)
        .await
        .map_err(CliError::Message)
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Commands::Run(args) => run(args),
        Commands::Serve(args) => serve(args).await,
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
