import asyncio
import json
import os
import re
import subprocess
import urllib.parse
import edge_tts
import requests
from openai import OpenAI

HISTORY_FILE = "history.txt"
METADATA_FILE = "metadata.txt"


def load_history() -> list[str]:
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def get_llm_client_and_model() -> tuple[OpenAI, str]:
    api_key = os.environ["LLM_API_KEY"].strip()

    if api_key.startswith("sk-or-"):
        client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
        )
        return client, "openrouter/free"

    # Default: Groq (gsk_...)
    client = OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )
    models = [
        m.id
        for m in client.models.list().data
        if "whisper" not in m.id.lower()
        and "guard" not in m.id.lower()
        and "tts" not in m.id.lower()
        and "embed" not in m.id.lower()
    ]
    preferred = [
        "llama-3.1-8b-instant",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3-32b",
    ]
    for p in preferred:
        if p in models:
            return client, p
    if not models:
        raise RuntimeError("No active text models found on your Groq account.")
    return client, models[0]


def generate_package(used_topics: list[str]) -> dict:
    client, model_id = get_llm_client_and_model()
    print(f"Using model: {model_id}")

    prompt = f"""
    Create a 40-second YouTube Short script about a surprising science, space, or history fact.
    Do not repeat any of these past topics: {used_topics[-50:]}.
    Return ONLY valid JSON with these exact keys:
    - "topic": short string summarizing the topic
    - "title": catchy YouTube Shorts title under 80 characters
    - "description": short description with #shorts
    - "narration": engaging spoken script (around 90 to 100 words, plain text only, no stage directions)
    - "image_prompts": array of 6 detailed visual scene descriptions matching the script
    """

    resp = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    raw = resp.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.strip("`").removeprefix("json").strip()
    return json.loads(raw)


async def make_audio(text: str, out_mp3: str = "voice.mp3") -> None:
    communicate = edge_tts.Communicate(text, voice="en-US-ChristopherNeural")
    await communicate.save(out_mp3)


def get_audio_duration(mp3_path: str) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        mp3_path,
    ]
    out = subprocess.check_output(cmd).decode().strip()
    return float(out)


def sanitize_prompt(text: str) -> str:
    cleaned = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    cleaned = re.sub(r"[\[\]\(\)]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:400]


def download_images(prompts: list[str]) -> list[str]:
    paths = []
    for idx, p in enumerate(prompts):
        clean_p = sanitize_prompt(p)
        encoded = urllib.parse.quote(
            f"{clean_p}, vertical 9:16, cinematic lighting, high detail, photorealistic"
        )
        url = (
            f"[https://image.pollinations.ai/prompt/](https://image.pollinations.ai/prompt/){encoded}"
            f"?width=1080&height=1920&nologo=true&seed={idx + 100}"
        )
        path = f"scene_{idx}.jpg"
        try:
            r = requests.get(url, timeout=90)
            r.raise_for_status()
            if len(r.content) < 2000:
                raise ValueError("Downloaded image too small")
            with open(path, "wb") as f:
                f.write(r.content)
        except Exception as exc:
            print(f"Image {idx} fallback ({exc}), generating solid frame...")
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=0x111827:s=1080x1920:d=1",
                    "-frames:v",
                    "1",
                    path,
                ],
                check=True,
            )
        paths.append(path)
    return paths


def render_video(
    image_paths: list[str], total_duration: float, out_mp4: str = "final.mp4"
) -> None:
    duration_per_img = max(total_duration / len(image_paths), 2.0)
    inputs = []
    filters = []
    concat_parts = []
    fps = 25
    frames = int(duration_per_img * fps) + 2

    for i, img in enumerate(image_paths):
        inputs.extend(["-loop", "1", "-t", f"{duration_per_img:.2f}", "-i", img])
        filters.append(
            f"[{i}:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
            f"zoompan=z='min(zoom+0.0012,1.12)':d={frames}:s=1080x1920:fps={fps},setsar=1[v{i}]"
        )
        concat_parts.append(f"[v{i}]")

    voice_idx = len(image_paths)
    inputs.extend(["-i", "voice.mp3"])
    has_music = os.path.exists("bg_music.mp3")
    if has_music:
        inputs.extend(["-stream_loop", "-1", "-i", "bg_music.mp3"])
        audio_filter = (
            f"[{voice_idx}:a]volume=1.0[va];"
            f"[{voice_idx+1}:a]volume=0.12[ma];"
            f"[va][ma]amix=inputs=2:duration=first[aout]"
        )
        audio_map = "[aout]"
    else:
        audio_filter = ""
        audio_map = f"{voice_idx}:a"

    filter_complex = (
        ";".join(filters)
        + f";{''.join(concat_parts)}concat=n={len(image_paths)}:v=1:a=0[vout]"
    )
    if audio_filter:
        filter_complex += f";{audio_filter}"

    cmd = [
        "ffmpeg",
        "-y",
        *inputs,
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
        "-map",
        audio_map,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        out_mp4,
    ]
    subprocess.run(cmd, check=True)


def save_metadata(pkg: dict) -> None:
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        f.write(f"{pkg['title']}\n\n{pkg['description']}\n")


def main() -> None:
    history = load_history()
    pkg = generate_package(history)
    asyncio.run(make_audio(pkg["narration"], "voice.mp3"))
    audio_len = get_audio_duration("voice.mp3")
    images = download_images(pkg["image_prompts"][:6])
    render_video(images, audio_len, "final.mp4")
    save_metadata(pkg)
    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        f.write(pkg["topic"] + "\n")
    print("Successfully built final.mp4!")


if __name__ == "__main__":
    main()
