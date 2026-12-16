#!/usr/bin/env python3
"""
run_experiment.py
Kode Eksperimen Desain Faktorial 3 x 2:
Pengaruh Teknik Prompting dan Bahasa Instruksi terhadap Akurasi LLM
dalam Mengklasifikasikan Pesan Penipuan Berbahasa Indonesia.

Penggunaan:
  1. Simpan dataset Kaggle (Steward, 2024) di folder data/, misal: data/sms_spam_indo.csv
  2. Set API key di environment variable:
     - OpenAI / OpenAI-compatible (Groq, DeepSeek, OpenRouter, dll): $env:OPENAI_API_KEY="sk-..."
     - Google Gemini: $env:GEMINI_API_KEY="AIza..."
     - Ollama lokal: tidak perlu API key (--provider ollama)
  3. Jalankan eksperimen:
     python run_experiment.py --dataset data/sms_spam_indo.csv --provider openai --model gpt-4o-mini
  4. Untuk uji coba alur (dry-run tanpa memanggil API):
     python run_experiment.py --dataset data/sms_spam_indo.csv --provider dry-run
"""

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

SEED = 2026

# ==============================================================================
# KAMUS TEMPLAT PROMPT (Bahasa Indonesia & Bahasa Inggris)
# ==============================================================================
PROMPTS: Dict[Tuple[str, str], str] = {
    ("zero-shot", "ID"): (
        "Anda adalah sistem pendeteksi pesan penipuan (scam) berbahasa Indonesia.\n"
        "Klasifikasikan pesan SMS berikut ke dalam salah satu dari dua label:\n"
        "- SCAM: pesan penipuan (hadiah palsu, permintaan transfer, kode OTP, tautan mencurigakan, dsb.)\n"
        "- NOT_SCAM: pesan normal atau promosi wajar\n\n"
        "Jawab HANYA dengan satu label persis: SCAM atau NOT_SCAM tanpa penjelasan tambahan.\n\n"
        "Pesan: {pesan}\n"
        "Label:"
    ),
    ("zero-shot", "EN"): (
        "You are an Indonesian scam message detection system.\n"
        "Classify the following Indonesian SMS message into one of two labels:\n"
        "- SCAM: fraudulent message (fake prize, transfer request, OTP phishing, suspicious link, etc.)\n"
        "- NOT_SCAM: normal message or legitimate promotion\n\n"
        "Respond ONLY with one exact label: SCAM or NOT_SCAM with no additional explanation.\n\n"
        "Message: {pesan}\n"
        "Label:"
    ),
    ("few-shot", "ID"): (
        "Anda adalah sistem pendeteksi pesan penipuan (scam) berbahasa Indonesia.\n"
        "Klasifikasikan pesan SMS ke dalam salah satu dari dua label: SCAM atau NOT_SCAM.\n"
        "Jawab HANYA dengan satu label persis: SCAM atau NOT_SCAM tanpa penjelasan tambahan.\n\n"
        "Berikut adalah beberapa contoh:\n"
        "{contoh_fewshot}\n\n"
        "Sekarang klasifikasikan pesan berikut:\n"
        "Pesan: {pesan}\n"
        "Label:"
    ),
    ("few-shot", "EN"): (
        "You are an Indonesian scam message detection system.\n"
        "Classify the Indonesian SMS message into one of two labels: SCAM or NOT_SCAM.\n"
        "Respond ONLY with one exact label: SCAM or NOT_SCAM with no additional explanation.\n\n"
        "Here are several examples:\n"
        "{contoh_fewshot}\n\n"
        "Now classify the following message:\n"
        "Message: {pesan}\n"
        "Label:"
    ),
    ("CoT", "ID"): (
        "Anda adalah sistem pendeteksi pesan penipuan (scam) berbahasa Indonesia.\n"
        "Klasifikasikan pesan SMS berikut ke dalam label SCAM (penipuan) atau NOT_SCAM (normal/promosi wajar).\n"
        "Mari berpikir langkah demi langkah secara singkat mengenai ciri-ciri pesan tersebut.\n"
        "Pada baris terakhir, tuliskan HANYA satu label akhir persis: SCAM atau NOT_SCAM.\n\n"
        "Pesan: {pesan}\n"
        "Analisis:"
    ),
    ("CoT", "EN"): (
        "You are an Indonesian scam message detection system.\n"
        "Classify the following Indonesian SMS message into SCAM (fraudulent) or NOT_SCAM (normal/legitimate promo).\n"
        "Let's think step by step briefly about the indicators in the message.\n"
        "On the final line, output ONLY one exact final label: SCAM or NOT_SCAM.\n\n"
        "Message: {pesan}\n"
        "Analysis:"
    ),
}


def load_and_clean_dataset(csv_path: str) -> pd.DataFrame:
    """Memuat dataset SMS Spam Indonesia (Steward, 2024), membersihkan duplikat & spasi,
    dan membinerkan label: 'spam' / '1' -> SCAM; 'ham' / '0' / '2' -> NOT_SCAM."""
    df = pd.read_csv(csv_path)

    # Deteksi otomatis nama kolom teks dan label
    cols_lower = {c.lower().strip(): c for c in df.columns}
    text_col = None
    for cand in ["pesan", "teks", "text", "sms", "message"]:
        if cand in cols_lower:
            text_col = cols_lower[cand]
            break
    label_col = None
    for cand in ["kategori", "label", "kelas", "class", "target"]:
        if cand in cols_lower:
            label_col = cols_lower[cand]
            break

    if text_col is None or label_col is None:
        raise ValueError(
            f"Kolom teks/label tidak ditemukan. Kolom tersedia: {list(df.columns)}"
        )

    df = df[[text_col, label_col]].copy()
    df.columns = ["teks", "label_asli"]

    # Buang baris kosong dan rapikan spasi tanpa mengubah substansi teks
    df = df.dropna(subset=["teks", "label_asli"]).copy()
    df["teks"] = df["teks"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df["teks"].str.len() > 0].drop_duplicates(subset=["teks"]).reset_index(drop=True)

    # Binerisasi label: mendukung format string ('spam'/'ham') maupun angka (0/1/2)
    lbl_str = df["label_asli"].astype(str).str.strip().str.lower()
    df["label_biner"] = lbl_str.apply(
        lambda x: "SCAM" if x in {"1", "spam", "scam", "fraud"} else "NOT_SCAM"
    )
    df.insert(0, "msg_id", range(1, len(df) + 1))

    return df


def prepare_fewshot_and_pool(
    df: pd.DataFrame, fewshot_path: str, seed: int = SEED
) -> Tuple[List[Dict], pd.DataFrame]:
    """Memilih 4 contoh few-shot (2 SCAM, 2 NOT_SCAM) secara acak dengan seed tetap,
    menyimpannya ke JSON, dan mengeluarkannya dari pool uji untuk mencegah data leakage."""
    rng = np.random.default_rng(seed)
    scam_df = df[df["label_biner"] == "SCAM"]
    not_scam_df = df[df["label_biner"] == "NOT_SCAM"]

    idx_scam = rng.choice(scam_df.index, size=2, replace=False)
    idx_not_scam = rng.choice(not_scam_df.index, size=2, replace=False)
    chosen_idx = list(idx_scam) + list(idx_not_scam)

    examples = []
    for idx in chosen_idx:
        row = df.loc[idx]
        examples.append({
            "msg_id": int(row["msg_id"]),
            "teks": row["teks"],
            "label": row["label_biner"]
        })

    Path(fewshot_path).parent.mkdir(parents=True, exist_ok=True)
    with open(fewshot_path, "w", encoding="utf-8") as f:
        json.dump({"random_seed": seed, "examples": examples}, f, indent=2, ensure_ascii=False)

    pool_df = df.drop(index=chosen_idx).reset_index(drop=True)
    return examples, pool_df


def format_fewshot_block(examples: List[Dict], bahasa: str) -> str:
    """Memformat blok contoh few-shot sesuai bahasa instruksi."""
    blocks = []
    for ex in examples:
        if bahasa == "ID":
            blocks.append(f"Pesan: {ex['teks']}\nLabel: {ex['label']}")
        else:
            blocks.append(f"Message: {ex['teks']}\nLabel: {ex['label']}")
    return "\n\n".join(blocks)


def parse_llm_output(raw_text: str, teknik: str) -> Tuple[str, bool]:
    """Aturan parsing seragam untuk semua perlakuan.
    Mengambil baris pertama (zero-shot/few-shot) atau baris terakhir tidak kosong (CoT);
    hanya valid jika cocok tepat dengan SCAM atau NOT_SCAM."""
    if not raw_text:
        return "INVALID", False

    lines = [ln.strip() for ln in raw_text.strip().splitlines() if ln.strip()]
    if not lines:
        return "INVALID", False

    target_line = lines[-1] if teknik == "CoT" else lines[0]
    cleaned = re.sub(r"^(label|answer|jawaban)\s*:\s*", "", target_line, flags=re.IGNORECASE)
    cleaned = cleaned.strip().strip("*`.\"\'").upper()

    if cleaned == "SCAM":
        return "SCAM", True
    elif cleaned == "NOT_SCAM":
        return "NOT_SCAM", True
    return "INVALID", False


def call_llm(
    prompt: str,
    provider: str,
    model: str,
    max_tokens: int,
    base_url: str = None,
    max_retries: int = 3,
) -> str:
    """Memanggil API LLM dengan temperature=0 dan mekanisme retry."""
    if provider == "dry-run":
        return "SCAM"

    for attempt in range(1, max_retries + 1):
        try:
            if provider == "openai":
                from openai import OpenAI
                client = OpenAI(base_url=base_url) if base_url else OpenAI()
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=max_tokens,
                )
                return resp.choices[0].message.content or ""

            elif provider == "gemini":
                from google import genai
                from google.genai import types
                client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
                resp = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        max_output_tokens=max_tokens,
                    ),
                )
                return resp.text or ""

            elif provider == "ollama":
                import urllib.request
                url = (base_url or "http://localhost:11434") + "/api/generate"
                payload = json.dumps({
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.0, "num_predict": max_tokens},
                }).encode("utf-8")
                req = urllib.request.Request(
                    url, data=payload, headers={"Content-Type": "application/json"}
                )
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data.get("response", "")

            else:
                raise ValueError(f"Provider tidak dikenal: {provider}")

        except Exception as e:
            if attempt == max_retries:
                print(f"[ERROR] Gagal setelah {max_retries} percobaan: {e}")
                return ""
            wait = 2 ** attempt
            print(f"[WARN] Percobaan {attempt} gagal ({e}). Mengulang dalam {wait} detik...")
            time.sleep(wait)
    return ""


def main():
    parser = argparse.ArgumentParser(description="Eksperimen Desain Faktorial 3x2 Prompting LLM")
    parser.add_argument("--dataset", required=True, help="Path file CSV dataset SMS Spam Indonesia")
    parser.add_argument("--rancangan", default="instrumen/rancangan_eksperimen.csv", help="Path rancangan eksperimen")
    parser.add_argument("--fewshot-out", default="instrumen/fewshot_examples.json", help="Path simpan contoh few-shot")
    parser.add_argument("--out-dir", default="hasil", help="Folder output hasil eksperimen")
    parser.add_argument("--provider", choices=["openai", "gemini", "ollama", "dry-run"], default="openai")
    parser.add_argument("--model", default="gpt-4o-mini", help="Nama dan versi model LLM")
    parser.add_argument("--base-url", default=None, help="Opsional: base URL untuk API OpenAI-compatible/Ollama")
    parser.add_argument("--delay", type=float, default=0.0, help="Jeda detik antar-request (hindari rate limit)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hasil_run_path = out_dir / "data_hasil_eksperimen.csv"
    hasil_pesan_path = out_dir / "prediksi_per_pesan.csv"

    print(f"Memuat dan membersihkan dataset: {args.dataset}")
    df_all = load_and_clean_dataset(args.dataset)
    print(f"Total pesan unik bersih: {len(df_all)} "
          f"(SCAM={(df_all['label_biner']=='SCAM').sum()}, "
          f"NOT_SCAM={(df_all['label_biner']=='NOT_SCAM').sum()})")

    examples, pool_df = prepare_fewshot_and_pool(df_all, args.fewshot_out, seed=SEED)
    print(f"4 contoh few-shot disimpan ke {args.fewshot_out}. Ukuran pool uji: {len(pool_df)}")

    df_rancangan = pd.read_csv(args.rancangan)

    # Fitur resume otomatis bila eksperimen sempat terhenti
    completed_runs = set()
    if hasil_run_path.exists():
        existing_runs = pd.read_csv(hasil_run_path)
        completed_runs = set(existing_runs["run_id"].tolist())
        print(f"Resume: {len(completed_runs)}/{len(df_rancangan)} run sudah selesai.")

    pool_scam = pool_df[pool_df["label_biner"] == "SCAM"].reset_index(drop=True)
    pool_not_scam = pool_df[pool_df["label_biner"] == "NOT_SCAM"].reset_index(drop=True)

    for _, run in df_rancangan.iterrows():
        run_id = int(run["run_id"])
        if run_id in completed_runs:
            continue

        teknik = run["teknik_prompting"]
        bahasa = run["bahasa_instruksi"]
        replikasi = int(run["replikasi"])
        sample_seed = int(run["sample_seed"])

        # Ambil 20 SCAM + 20 NOT_SCAM secara acak
        rng_run = np.random.default_rng(sample_seed)
        samp_scam = pool_scam.iloc[rng_run.choice(len(pool_scam), size=20, replace=False)]
        samp_not = pool_not_scam.iloc[rng_run.choice(len(pool_not_scam), size=20, replace=False)]
        batch = pd.concat([samp_scam, samp_not], ignore_index=True)
        batch = batch.iloc[rng_run.permutation(len(batch))].reset_index(drop=True)

        template = PROMPTS[(teknik, bahasa)]
        fewshot_str = format_fewshot_block(examples, bahasa) if teknik == "few-shot" else ""
        max_tokens = 256 if teknik == "CoT" else 16

        benar = 0
        invalid = 0
        pred_rows = []
        t0 = time.time()

        for msg_idx, msg in batch.iterrows():
            prompt = template.format(pesan=msg["teks"], contoh_fewshot=fewshot_str)
            raw_resp = call_llm(
                prompt=prompt,
                provider=args.provider,
                model=args.model,
                max_tokens=max_tokens,
                base_url=args.base_url,
            )
            pred_label, is_valid = parse_llm_output(raw_resp, teknik)
            if not is_valid:
                invalid += 1
            is_correct = int(is_valid and pred_label == msg["label_biner"])
            benar += is_correct

            pred_rows.append({
                "run_id": run_id,
                "teknik_prompting": teknik,
                "bahasa_instruksi": bahasa,
                "replikasi": replikasi,
                "urutan_pesan": msg_idx + 1,
                "msg_id": int(msg["msg_id"]),
                "label_asli": msg["label_biner"],
                "prediksi": pred_label,
                "format_valid": int(is_valid),
                "benar": is_correct,
                "raw_output": raw_resp.replace("\n", " \\n "),
            })

            if args.delay > 0:
                time.sleep(args.delay)

        durasi = round(time.time() - t0, 2)
        akurasi = (benar / 40.0) * 100.0

        run_summary = pd.DataFrame([{
            "run_id": run_id,
            "teknik_prompting": teknik,
            "bahasa_instruksi": bahasa,
            "replikasi": replikasi,
            "model_llm": args.model,
            "n_pesan": 40,
            "jumlah_benar": benar,
            "jumlah_invalid": invalid,
            "akurasi": round(akurasi, 4),
            "durasi_detik": durasi,
        }])

        # Append per run agar aman jika terjadi interupsi
        run_summary.to_csv(
            hasil_run_path, mode="a", header=not hasil_run_path.exists(), index=False
        )
        pd.DataFrame(pred_rows).to_csv(
            hasil_pesan_path, mode="a", header=not hasil_pesan_path.exists(), index=False
        )

        print(
            f"[Run {run_id:03d}/102] {teknik:9s} | {bahasa} | Rep {replikasi:02d} "
            f"| Benar: {benar:2d}/40 | Akurasi: {akurasi:6.2f}% | Invalid: {invalid} | {durasi}s"
        )

    print(f"\nEksperimen selesai! Hasil tersimpan di {hasil_run_path} dan {hasil_pesan_path}.")


if __name__ == "__main__":
    main()
