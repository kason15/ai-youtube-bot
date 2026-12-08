import asyncio
import json
import os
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


def generate_package(used_topics: list[str]) -> dict:
    client = OpenAI(
        api_key=os.environ["LLM_API_KEY"],
        base_url="https://api.groq.com/openai/v1",
    )
    prompt = f"""
    Create a 40-second YouTube Short script about a surprising science or history fact.
    Do not repeat any of these past topics: {used_topics[-50:]}.
    Return ONLY valid JSON with keys:
    - "topic": short string
    - "title": catchy YouTube Shorts title under 80 chars
    - "description": short description with #shorts
    - "narration": spoken script (around 95 words)
    - "image_prompts": array of 6 detailed visual scene descriptions
    """
    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)


async def make_audio(text: str, out_mp3: str = "voice.mp3") -> None:
    communicate = edge_tts.Communicate(text, voice="en-US-ChristopherNeural")
    await communicate.save(out_mp3)


def download_images(prompts: list[str]) -> list[str]:
    paths = []
    for idx, p in enumerate(prompts):
        encoded = urllib.parse.quote(
            f"{p}, vertical 9:16, cinematic lighting, high detail"
        )
        url = f"https://image.pollinations.ai/prompt/{encoded}?width=1080&height=1920&nologo=true"
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        path = f"scene_{idx}.jpg"
        with open(path, "wb") as f:
            f.write(r.content)
        paths.append(path)
    return paths


def render_video(
    image_paths: list[str], duration_per_img: float = 6.5, out_mp4: str = "final.mp4"
) -> None:
    inputs = []
    filters = []
    concat_parts = []
    fps = 25
    frames = int(duration_per_img * fps)

    for i, img in enumerate(image_paths):
        inputs.extend(["-loop", "1", "-t", str(duration_per_img), "-i", img])
        filters.append(
            f"[{i}:v]scale=1080:1920,zoompan=z='min(zoom+0.0015,1.15)':d={frames}:s=1080x1920:fps={fps},setsar=1[v{i}]"
        )
        concat_parts.append(f"[v{i}]")

    voice_idx = len(image_paths)
    inputs.extend(["-i", "voice.mp3"])
    has_music = os.path.exists("bg_music.mp3")
    if has_music:
        inputs.extend(["-stream_loop", "-1", "-i", "bg_music.mp3"])
        audio_filter = f"[{voice_idx}:a]volume=1.0[va];[{voice_idx+1}:a]volume=0.12[ma];[va][ma]amix=inputs=2:duration=first[aout]"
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
        f.write(f"**{pkg['title']}**\n\n{pkg['description']}\n")


def main() -> None:
    history = load_history()
    pkg = generate_package(history)
    asyncio.run(make_audio(pkg["narration"]))
    images = download_images(pkg["image_prompts"])
    render_video(images)
    save_metadata(pkg)
    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        f.write(pkg["topic"] + "\n")


if __name__ == "__main__":
    main()
