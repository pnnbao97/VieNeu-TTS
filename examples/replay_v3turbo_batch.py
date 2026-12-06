"""Replay a recorded native FP32 batch and inspect its EOS decisions."""
import argparse
import hashlib
import json
from pathlib import Path
import platform


def _workspace_path(value):
    root = Path.cwd().resolve()
    path = Path(value).resolve()
    if not path.is_relative_to(root):
        raise argparse.ArgumentTypeError("Paths must stay inside the current working directory")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=_workspace_path, required=True,
                        help="Recorded batch, sampling settings and voice conditioning JSON")
    parser.add_argument("--out", type=_workspace_path, required=True,
                        help="New output directory inside the current working directory")
    parser.add_argument("--checkpoint", type=_workspace_path,
                        help="Local snapshot containing update/; otherwise download the recorded revision")
    parser.add_argument("--expected-codes", type=_workspace_path,
                        help="Optional recorded target RVQ codes (.npy) to compare with the replay")
    args = parser.parse_args()
    if not args.inputs.is_file():
        parser.error("--inputs must name an existing file")
    if args.expected_codes and not args.expected_codes.is_file():
        parser.error("--expected-codes must name an existing file")
    if args.checkpoint and not args.checkpoint.is_dir():
        parser.error("--checkpoint must name an existing directory")
    if args.out.exists():
        parser.error("--out must name a new directory")

    import numpy as np
    import soundfile as sf
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from vieneu import Vieneu

    data = json.loads(args.inputs.read_text(encoding="utf-8"))
    target = data["target_index"]
    if not 0 <= target < len(data["batch"]):
        raise ValueError("target_index must select a row in batch")
    if not torch.cuda.is_available():
        raise RuntimeError("This native CUDA batch reproduction requires a CUDA GPU")
    checkpoint = args.checkpoint or Path(snapshot_download(
        "pnnbao-ump/VieNeu-TTS-v3-Turbo", revision=data["checkpoint_revision"],
        allow_patterns=["update/*", "config.json", "speaker_encoder.onnx", "denoiser.onnx"],
    ))
    weights_hash = hashlib.sha256()
    with (checkpoint / "update/model.safetensors").open("rb") as weights:
        for block in iter(lambda: weights.read(1024 * 1024), b""):
            weights_hash.update(block)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    args.out.mkdir(parents=True, exist_ok=False)
    tts = Vieneu(mode="v3turbo", backbone_repo=str(checkpoint), model_subfolder="update",
                 device="cuda", backend="pytorch", dtype="float32",
                 max_batch_size=len(data["batch"]), max_streams=1, babble_retries=0)
    original_decode = tts.engine._decode_codes
    hook = None
    try:
        batch = tts._get_batch_engine()
        batch.use_fused = False
        batch.babble_retries = 0
        speaker = np.asarray(data["voice"]["speaker_emb"], dtype=np.float32)
        reference = np.asarray(data["voice"]["codes"], dtype=np.int64)
        requests = [{"phonemes": row["phonemes"], "speaker_emb": speaker,
                     "ref_codes": reference, "use_ref_codes": True} for row in data["batch"]]
        codes, trace = [], []
        config = tts.engine.config

        def record_codes(value):
            codes.append(value.detach().cpu().numpy().copy())
            return original_decode(value)

        def record_logits(module, inputs, output):
            row = output[target].detach().float().cpu().numpy()
            top = np.argsort(row)[-5:][::-1]
            trace.append({"frame": len(trace), "top_ids": top.tolist(),
                          "top_logits": row[top].tolist(),
                          "eos_logit": float(row[config.speech_generation_end_token_id]),
                          "sgs_logit": float(row[config.speech_generation_start_token_id])})

        tts.engine._decode_codes = record_codes
        hook = tts.engine.model.text_lm_head.register_forward_hook(record_logits)
        torch.manual_seed(data["seed"])
        torch.cuda.manual_seed_all(data["seed"])
        waves = batch.generate_batch(requests, **data["sampling"],
                                     max_new_frames=data["batch_frame_cap"], max_retries=0)
        if len(codes) != len(requests) or len(waves) != len(requests):
            raise RuntimeError("Replay did not produce one decoded output per request")
        target_codes = codes[target]
        sf.write(args.out / "target.wav", waves[target], 48000, subtype="FLOAT")
        np.save(args.out / "target.codes.npy", target_codes)
        report = {
            "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(),
            "dtype": str(next(tts.engine.model.parameters()).dtype),
            "checkpoint_revision": data["checkpoint_revision"],
            "checkpoint_path": str(checkpoint.resolve()), "checkpoint_sha256": weights_hash.hexdigest(),
            "codec_revision": getattr(tts.engine.audio_tokenizer.config, "_commit_hash", None),
            "seed": data["seed"], "sampling": data["sampling"], "batch_size": len(requests),
            "target_index": target, "target_text": data["batch"][target].get("text"),
            "frames": len(target_codes), "seconds": len(waves[target]) / 48000,
            "frames_per_row": [len(value) for value in codes],
            "eos_id": config.speech_generation_end_token_id,
            "sgs_id": config.speech_generation_start_token_id,
            "trace": trace[:len(target_codes)],
        }
        if args.expected_codes:
            expected = np.load(args.expected_codes, allow_pickle=False)
            report.update(expected_frames=len(expected),
                          expected_codes_identical=bool(np.array_equal(target_codes, expected)))
        (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({key: value for key, value in report.items()
                          if key not in ("trace", "frames_per_row")}, indent=2))
    finally:
        if hook is not None:
            hook.remove()
        tts.engine._decode_codes = original_decode
        tts.close()


if __name__ == "__main__":
    main()
