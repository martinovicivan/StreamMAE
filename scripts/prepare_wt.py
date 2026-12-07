"""Download the WT++ videos and store each one as an LMDB of JPEG frames.

    python scripts/prepare_wt.py --check                                  # can all videos be downloaded?
    python scripts/prepare_wt.py --out /data/wt_lmdbs                     # all 58 videos
    python scripts/prepare_wt.py --out /data/wt_lmdbs --videos London     # WT++12h only

For every video of wt_videos.csv (next to this script): download the 720p H.264 stream
from YouTube (yt-dlp), skip the intro (start_trim_s), extract JPEG frames at 30 fps
(ffmpeg, -q:v 4) and write <out>/<video>.lmdb, the format read by
data.videoframe_backend=lmdb: the JPEG bytes of frame i under frame/{i:09d} and the frame
count under __len__.

--every 8 keeps only every 8th frame (3.75 fps, the frames that data.videoframe_step=8
reads). Train with data.videoframe_step=1 then. Finished videos are skipped.
"""

import argparse
import csv
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path

import lmdb

MANIFEST = Path(__file__).with_name("wt_videos.csv")
FORMAT = "298/bv*[height=720][vcodec^=avc1]"  # 720p H.264 video stream, no audio


def url(youtube_id):
    return f"https://www.youtube.com/watch?v={youtube_id}"


def _letters(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", text.lower())


def check(row, yt_dlp):
    """Ask YouTube for the stream that would be downloaded, without downloading it."""
    result = subprocess.run(yt_dlp + ["--simulate", "--format", FORMAT,
                             "--print", "%(format_id)s|%(width)sx%(height)s|%(fps)s|%(duration)s|%(title)s",
                             url(row["youtube_id"])], capture_output=True, text=True)
    if result.returncode != 0:
        return "FAIL", result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "yt-dlp failed"
    format_id, size, fps, duration, title = result.stdout.strip().split("|", 4)
    hours = (float(duration) - float(row["start_trim_s"])) / 3600
    status = "ok" if hours > 0 else "FAIL"
    if status == "ok" and format_id != "298":
        status = "FORMAT"  # not the 720p60 stream that we used: check by hand
    elif status == "ok" and _letters(row["video"]) not in _letters(title):
        status = "TITLE"  # the city is not in the YouTube title: check by hand
    return status, f"{size} {fps} fps (format {format_id}), {hours:.2f} h after the trim | {title}"


def download(video, youtube_id, raw_dir, yt_dlp):
    mp4 = raw_dir / f"{video}.mp4"
    if not mp4.exists():  # yt-dlp resumes an interrupted download (.part file)
        subprocess.run(yt_dlp + ["--continue", "--format", FORMAT, "--output", str(mp4), url(youtube_id)],
                       check=True)
    return mp4


def extract_frames(mp4, start_trim, every, frames_dir, ffmpeg):
    vf = "fps=30" if every == 1 else f"fps=30,select=not(mod(n\\,{every}))"
    subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-ss", str(start_trim), "-i", str(mp4), "-map", "0:v:0", "-an", "-vf", vf]
                   + (["-fps_mode", "passthrough"] if every > 1 else [])
                   + ["-q:v", "4", "-start_number", "0", str(frames_dir / "%09d.jpg")], check=True)
    frames = sorted(frames_dir.glob("*.jpg"))
    if not frames:
        raise RuntimeError(f"ffmpeg extracted no frames from {mp4}")
    return frames


def write_lmdb(frames, path):
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    map_size = 2 * sum(f.stat().st_size for f in frames) + (1 << 30)
    env = lmdb.open(str(tmp), map_size=map_size, subdir=True, readahead=False, meminit=False)
    for start in range(0, len(frames), 10000):
        with env.begin(write=True) as txn:
            for i, frame in enumerate(frames[start:start + 10000], start):
                txn.put(f"frame/{i:09d}".encode(), frame.read_bytes())
    with env.begin(write=True) as txn:
        txn.put(b"__len__", str(len(frames)).encode())
    env.close()
    tmp.rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="folder for the <video>.lmdb files")
    parser.add_argument("--videos", nargs="+", help="subset of wt_videos.csv (default: all)")
    parser.add_argument("--every", type=int, default=1, help="keep every n-th frame of the 30 fps video")
    parser.add_argument("--check", action="store_true", help="only check that every video can be downloaded")
    parser.add_argument("--download-only", action="store_true", help="only download the videos to <out>/raw")
    parser.add_argument("--keep-mp4", action="store_true", help="keep the downloaded videos in <out>/raw")
    parser.add_argument("--yt-dlp", default="yt-dlp")
    parser.add_argument("--cookies", help="cookies file passed to yt-dlp")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    yt_dlp = [args.yt_dlp, "--ignore-config", "--no-playlist"] + (["--cookies", args.cookies] if args.cookies else [])

    rows = list(csv.DictReader(open(MANIFEST)))
    if args.videos:
        unknown = set(args.videos) - {r["video"] for r in rows}
        if unknown:
            parser.error(f"unknown videos {sorted(unknown)}, see {MANIFEST}")
        rows = [r for r in rows if r["video"] in args.videos]
    if args.every < 1:
        parser.error("--every must be >= 1")
    if args.check:
        status = {}
        for row in rows:
            status[row["video"]], message = check(row, yt_dlp)
            print(f"{status[row['video']]:6s} {row['video']:15s} {message}", flush=True)
        failed = [v for v, s in status.items() if s == "FAIL"]
        title = [v for v, s in status.items() if s == "TITLE"]
        fmt = [v for v, s in status.items() if s == "FORMAT"]
        print(f"{len(rows) - len(failed)}/{len(rows)} videos available"
              + (f". Failed: {failed}" if failed else "")
              + (f". City not in the title (check by hand): {title}" if title else "")
              + (f". Not format 298 (720p60, check by hand): {fmt}" if fmt else ""))
        raise SystemExit(1 if failed else 0)
    if args.out is None:
        parser.error("--out is required")
    raw_dir, work_dir = args.out / "raw", args.out / "tmp"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for row in rows:
        video = row["video"]
        database = args.out / f"{video}.lmdb"
        if database.exists():
            print(f"{video}: {database} exists, skipped")
            continue
        mp4 = download(video, row["youtube_id"], raw_dir, yt_dlp)
        if args.download_only:
            continue
        frames_dir = work_dir / video
        shutil.rmtree(frames_dir, ignore_errors=True)
        frames_dir.mkdir(parents=True)
        frames = extract_frames(mp4, row["start_trim_s"], args.every, frames_dir, args.ffmpeg)
        write_lmdb(frames, database)
        shutil.rmtree(frames_dir)
        if not args.keep_mp4:
            mp4.unlink()
        print(f"{video}: {len(frames)} frames -> {database}")
    for folder in (work_dir, raw_dir):  # remove when empty
        if folder.exists() and not any(folder.iterdir()):
            folder.rmdir()


if __name__ == "__main__":
    main()
