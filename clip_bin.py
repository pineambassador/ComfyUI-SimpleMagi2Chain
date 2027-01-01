"""Simple MAGI-2 Clip Bin: keep every clip you make, watch them, pick the good ones, join them into one final video."""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime

BIN_FILE = "bin.json"
SESSION_START = datetime.now().isoformat(timespec="seconds")
REJECTED = "rejected"
CONTINUATION_SUFFIX = ".magi2ctx.safetensors"
WORKFLOW_SUFFIX = ".workflow.json"
CLIPS = "clips"
_locks = {}
_locks_guard = threading.Lock()


def _lock(path):
    with _locks_guard:
        return _locks.setdefault(os.path.abspath(path), threading.RLock())


def _output_root():
    import folder_paths
    return os.path.abspath(folder_paths.get_output_directory())


def safe_bin_name(value):
    text = str(value or "").replace("\\", "/").strip().strip("/")
    parts = [re.sub(r"[^A-Za-z0-9 ._-]+", "_", part).strip(" ._-") for part in text.split("/")]
    parts = [part[:96] for part in parts if part]
    return "/".join(parts[:6]) or "Magi2_Clip_Bin"


def expand_name(value, now=None):
    now = now or datetime.now()

    def replace(match):
        pattern = match.group(1)
        for source, target in (("yyyy", "%Y"), ("yy", "%y"), ("MM", "%m"), ("dd", "%d"),
                               ("HH", "%H"), ("mm", "%M"), ("ss", "%S")):
            pattern = pattern.replace(source, target)
        try:
            return now.strftime(pattern)
        except ValueError:
            return now.strftime("%Y-%m-%d")

    text = re.sub(r"%date:([^%]+)%", replace, str(value or "Final"), flags=re.I)
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    return text[:120] or "Final"


def bin_from_prompt(prompt, fallback="Magi2_Clip_Bin"):
    if isinstance(prompt, dict):
        for node in prompt.values():
            if isinstance(node, dict) and node.get("class_type") == "SimpleMagi2ClipBin":
                value = (node.get("inputs") or {}).get("bin_name")
                if isinstance(value, str) and value.strip():
                    return value
    return fallback


def bin_dir(name, root=None):
    root = os.path.abspath(root or _output_root())
    path = os.path.abspath(os.path.join(root, safe_bin_name(name)))
    if os.path.commonpath([root, path]) != root or path == root:
        raise ValueError("The clip bin must be a folder inside ComfyUI's output folder.")
    return path


def _drop_continuation(clip_path):
    for suffix in (CONTINUATION_SUFFIX, WORKFLOW_SUFFIX):
        try:
            os.unlink(clip_path + suffix)
        except OSError:
            pass


def run_metadata(prompt=None, extra_pnginfo=None):
    tags = {}
    if prompt:
        tags["prompt"] = json.dumps(prompt, ensure_ascii=False, separators=(",", ":"))
    if isinstance(extra_pnginfo, dict):
        for key, value in extra_pnginfo.items():
            tags[str(key)] = value if isinstance(value, str) else json.dumps(
                value, ensure_ascii=False, separators=(",", ":")
            )
    return tags


def video_metadata(path):
    try:
        import av
        with av.open(path) as container:
            found = dict(container.metadata or {})
    except Exception:
        return {}
    tags = {key: found[key] for key in ("prompt", "workflow") if found.get(key)}
    if not tags and found.get("comment"):
        try:
            comment = json.loads(found["comment"])
            tags = {
                key: (value if isinstance(value, str) else json.dumps(value, separators=(",", ":")))
                for key, value in comment.items()
                if key in ("prompt", "workflow") and value
            }
        except (TypeError, ValueError):
            pass
    return tags


def clip_metadata(path):
    try:
        with open(path + WORKFLOW_SUFFIX, encoding="utf-8") as handle:
            tags = json.load(handle)
        if isinstance(tags, dict) and tags:
            return {str(k): str(v) for k, v in tags.items()}
    except (OSError, ValueError):
        pass
    return video_metadata(path)


def embed_metadata(path, tags, ffmpeg):
    if not tags:
        return False
    comment = {}
    for key, value in tags.items():
        try:
            comment[key] = json.loads(value)
        except (TypeError, ValueError):
            comment[key] = value
    fields = dict(tags, comment=json.dumps(comment, ensure_ascii=False, separators=(",", ":")))

    def escape(value):
        text = str(value).replace("\\", "\\\\")
        for ch in ("=", ";", "#"):
            text = text.replace(ch, "\\" + ch)
        return text.replace("\n", "\\\n")

    listing_file, temporary = path + ".meta.txt", path + ".meta.mp4"
    try:
        with open(listing_file, "w", encoding="utf-8") as handle:
            handle.write(";FFMETADATA1\n" + "".join(f"{escape(k)}={escape(v)}\n" for k, v in fields.items()))
        _run([
            ffmpeg, "-y", "-i", path, "-f", "ffmetadata", "-i", listing_file,
            "-map", "0", "-map_metadata", "1", "-c", "copy",
            "-movflags", "+faststart+use_metadata_tags", temporary,
        ])
        os.replace(temporary, path)
        return True
    finally:
        for leftover in (listing_file, temporary):
            if os.path.exists(leftover):
                os.unlink(leftover)


def _clear_folder(folder):
    try:
        names = os.listdir(folder)
    except OSError:
        return
    for name in names:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            try:
                os.unlink(path)
            except OSError:
                pass


def _read(directory):
    with _lock(directory):
        try:
            with open(os.path.join(directory, BIN_FILE), encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            data = {}
        data = data if isinstance(data, dict) else {}
        if data.get("session") != SESSION_START and os.path.isdir(directory):
            _clear_folder(os.path.join(directory, CLIPS))
            _clear_folder(os.path.join(directory, REJECTED))
            finals = [f for f in data.get("finals") or [] if isinstance(f, dict)]
            data = {"clips": [], "finals": finals[-10:], "next": 1, "session": SESSION_START}
            _write(directory, data)
    clips = [c for c in data.get("clips") or [] if isinstance(c, dict) and isinstance(c.get("file"), str)]
    clips = [c for c in clips if os.path.isfile(os.path.join(directory, CLIPS, os.path.basename(c["file"])))]
    finals = [f for f in data.get("finals") or [] if isinstance(f, dict)]
    return {"clips": clips, "finals": finals[-10:], "next": int(data.get("next") or 1), "session": SESSION_START}


def _write(directory, data):
    os.makedirs(directory, exist_ok=True)
    temporary = os.path.join(directory, BIN_FILE + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=1)
    os.replace(temporary, os.path.join(directory, BIN_FILE))


def probe(path):
    try:
        import av
    except ImportError:
        return None
    try:
        with av.open(path) as container:
            video = container.streams.video[0] if container.streams.video else None
            audio = container.streams.audio[0] if container.streams.audio else None
            duration = float(container.duration or 0) / 1_000_000.0
            if not duration and video is not None and video.duration and video.time_base:
                duration = float(video.duration * video.time_base)
            info = {"duration": round(duration, 3)}
            if video is not None and video.frames and (video.average_rate or video.guessed_rate):
                info["video_seconds"] = float(video.frames / (video.average_rate or video.guessed_rate))
            elif video is not None and video.duration and video.time_base:
                info["video_seconds"] = float(video.duration * video.time_base)
            if video is not None:
                ctx = video.codec_context
                info["video"] = [
                    str(ctx.name), int(ctx.width), int(ctx.height),
                    str(ctx.format.name if ctx.format is not None else ""),
                    str(video.average_rate or video.guessed_rate or ""),
                ]
            if audio is not None:
                ctx = audio.codec_context
                info["audio"] = [str(ctx.name), int(ctx.sample_rate or 0), int(ctx.channels or 0)]
            return info
    except Exception:
        return None


def chat_choice():
    """Read the selected prompt card from ComfyUI-Director-Chat (supports both magi2chat_chosen and h3chat_chosen)."""
    try:
        from server import PromptServer
        prompt_id = getattr(PromptServer.instance, "last_prompt_id", None)
    except Exception:
        return None
    for module in list(sys.modules.values()):
        mod_name = str(getattr(module, "__name__", ""))
        if not mod_name.endswith("prompt_chat"):
            continue
        for attr in ("magi2chat_chosen", "h3chat_chosen"):
            chosen = getattr(module, attr, None)
            if callable(chosen):
                try:
                    found = chosen(prompt_id)
                except Exception:
                    return None
                if found:
                    return found
    return None


def prompts_text(prompts):
    blocks = []
    for number, item in enumerate(prompts or [], 1):
        how = "continues the clip before" if item.get("continue") else "new scene"
        head = f"=== Clip {number} · {item.get('clip') or '?'} · {how} ==="
        blocks.append(head + "\n" + (str(item.get("prompt") or "").strip() or "(no prompt recorded)"))
    return "\n\n".join(blocks) + "\n"


def add_clip(name, source, root=None, chosen=None, metadata=None):
    source = os.path.abspath(str(source or ""))
    if not os.path.isfile(source):
        raise FileNotFoundError(f"Simple MAGI-2 Clip Bin: clip does not exist: {source}")
    directory = bin_dir(name, root)
    clips_dir = os.path.join(directory, CLIPS)
    if os.path.commonpath([clips_dir, source]) == clips_dir:
        return None
    with _lock(directory):
        data = _read(directory)
        os.makedirs(clips_dir, exist_ok=True)
        number = data["next"]
        target = os.path.join(clips_dir, "take_%04d%s" % (number, os.path.splitext(source)[1].lower() or ".mp4"))
        while os.path.exists(target):
            number += 1
            target = os.path.join(clips_dir, "take_%04d.mp4" % number)
        shutil.copy2(source, target)
        if os.path.isfile(source + CONTINUATION_SUFFIX):
            shutil.copy2(source + CONTINUATION_SUFFIX, target + CONTINUATION_SUFFIX)
        if metadata:
            try:
                with open(target + WORKFLOW_SUFFIX, "w", encoding="utf-8") as handle:
                    json.dump(metadata, handle, ensure_ascii=False)
            except OSError:
                pass
        info = probe(target) or {}
        clip = {
            "file": os.path.basename(target),
            "added": datetime.now().isoformat(timespec="seconds"),
            "source": os.path.basename(source),
            "duration": info.get("duration", 0),
        }
        if chosen and str(chosen.get("prompt") or "").strip():
            clip["prompt"] = str(chosen["prompt"]).strip()
            clip["continue"] = bool(chosen.get("continue"))
        data["clips"].append(clip)
        data["next"] = number + 1
        _write(directory, data)
        return clip


def listing(name, root=None, since=None):
    directory = bin_dir(name, root)
    output = os.path.abspath(root or _output_root())
    data = _read(directory)
    sub = os.path.relpath(os.path.join(directory, CLIPS), output).replace("\\", "/")
    clips = []
    for clip in data["clips"]:
        path = os.path.join(directory, CLIPS, clip["file"])
        clips.append(dict(clip, subfolder=sub, type="output", stamp=int(os.path.getmtime(path))))
    finals = []
    since = SESSION_START if since is None else since
    for final in data["finals"]:
        if str(final.get("made") or "") < since:
            continue
        path = os.path.join(output, str(final.get("path") or ""))
        if os.path.isfile(path):
            finals.append(dict(
                final,
                filename=os.path.basename(path),
                subfolder=os.path.dirname(final["path"]).replace("\\", "/"),
                type="output",
            ))
    return {"bin": safe_bin_name(name), "clips": clips, "finals": finals}


def delete_clip(name, file, root=None):
    directory = bin_dir(name, root)
    file = os.path.basename(str(file or ""))
    with _lock(directory):
        data = _read(directory)
        if not any(c["file"] == file for c in data["clips"]):
            raise FileNotFoundError("that clip is not in the bin")
        path = os.path.join(directory, CLIPS, file)
        if os.path.isfile(path):
            os.unlink(path)
        _drop_continuation(path)
        data["clips"] = [c for c in data["clips"] if c["file"] != file]
        _write(directory, data)


def reject_clip(name, file, problem="", root=None):
    directory = bin_dir(name, root)
    file = os.path.basename(str(file or ""))
    with _lock(directory):
        data = _read(directory)
        clip = next((c for c in data["clips"] if c["file"] == file), None)
        if clip is None:
            raise FileNotFoundError("that clip is not in the bin")
        path = os.path.join(directory, CLIPS, file)
        rejected = os.path.join(directory, REJECTED)
        os.makedirs(rejected, exist_ok=True)
        target = os.path.join(rejected, file)
        if os.path.exists(target):
            stem, ext = os.path.splitext(file)
            target = os.path.join(rejected, f"{stem}_{int(time.time())}{ext}")
        if os.path.isfile(path):
            shutil.move(path, target)
        _drop_continuation(path)
        note = str(problem or "rejected by auto review").strip()
        if clip.get("prompt"):
            note += "\n\nPrompt:\n" + clip["prompt"]
        with open(os.path.splitext(target)[0] + ".txt", "w", encoding="utf-8") as handle:
            handle.write(note + "\n")
        data["clips"] = [c for c in data["clips"] if c["file"] != file]
        _write(directory, data)
    return target


def find_ffmpeg():
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _run(command):
    result = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace"
    )
    if result.returncode:
        tail = "\n".join(result.stderr.splitlines()[-15:])
        raise RuntimeError(f"ffmpeg failed ({result.returncode}):\n{tail}")


def _audio_track(paths, infos, first_input, rate):
    inputs, filters, labels = [], [], ""
    extra = first_input + len(paths)
    for n, (_path, info) in enumerate(zip(paths, infos)):
        seconds = max(0.04, float((info or {}).get("video_seconds") or (info or {}).get("duration") or 0.04))
        if info and info.get("audio"):
            source = f"[{first_input + n}:a]"
        else:
            inputs += ["-f", "lavfi", "-t", f"{seconds:.6f}", "-i", f"anullsrc=channel_layout=stereo:sample_rate={rate}"]
            source = f"[{extra}:a]"
            extra += 1
        filters.append(
            f"{source}aresample={rate}:async=1:min_hard_comp=0.01:first_pts=0,"
            f"aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"atrim=end={seconds:.6f},apad=whole_dur={seconds:.6f},asetpts=N/SR/TB[a{n}]"
        )
        labels += f"[a{n}]"
    return inputs, filters, labels


def join(paths, target, ffmpeg):
    infos = [probe(path) for path in paths]
    same = all(infos) and all(i.get("video") == infos[0].get("video") for i in infos)
    with_sound = any(i and i.get("audio") for i in infos)
    rate = next((i["audio"][1] for i in infos if i and i.get("audio") and i["audio"][1]), 44100)
    temporary = target + ".joining.mp4"
    video_only = target + ".video.mp4"
    listing_file = target + ".list.txt"
    try:
        if same:
            with open(listing_file, "w", encoding="utf-8") as handle:
                for path in paths:
                    handle.write("file '%s'\n" % path.replace("\\", "/").replace("'", "'\\''"))
            if not with_sound:
                _run([ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", listing_file, "-map", "0:v", "-c", "copy", "-movflags", "+faststart", temporary])
            else:
                _run([ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", listing_file, "-map", "0:v", "-c", "copy", video_only])
                command = [ffmpeg, "-y", "-i", video_only]
                for path in paths:
                    command += ["-i", path]
                inputs, filters, labels = _audio_track(paths, infos, 1, rate)
                filters.append(f"{labels}concat=n={len(paths)}:v=0:a=1[a]")
                command += inputs + [
                    "-filter_complex", ";".join(filters), "-map", "0:v", "-map", "[a]",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", temporary,
                ]
                _run(command)
            method = "stream copy" + (" (sound rebuilt in sync)" if with_sound else "")
        else:
            first = next((i for i in infos if i and i.get("video")), None)
            width, height = (first["video"][1], first["video"][2]) if first else (896, 512)
            fps = first["video"][4] if first and first["video"][4] else "25/2"
            command, filters, chain = [ffmpeg, "-y"], [], ""
            for path in paths:
                command += ["-i", path]
            for n in range(len(paths)):
                filters.append(
                    f"[{n}:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
                    f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps},format=yuv420p[v{n}]"
                )
            if with_sound:
                inputs, sound, _ = _audio_track(paths, infos, 0, rate)
                command += inputs
                filters += sound
            for n in range(len(paths)):
                chain += f"[v{n}]" + (f"[a{n}]" if with_sound else "")
            filters.append(f"{chain}concat=n={len(paths)}:v=1:a={1 if with_sound else 0}[v]" + ("[a]" if with_sound else ""))
            command += ["-filter_complex", ";".join(filters), "-map", "[v]"] + (["-map", "[a]"] if with_sound else [])
            command += ["-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
            command += (["-c:a", "aac", "-b:a", "256k"] if with_sound else []) + ["-movflags", "+faststart", temporary]
            _run(command)
            method = "re-encoded (clips differ in size or frame rate)"
        os.replace(temporary, target)
        return method
    finally:
        for leftover in (temporary, video_only, listing_file):
            if os.path.exists(leftover):
                os.unlink(leftover)


FINAL_PICK = "final:"


def assemble(name, files, final_name, root=None, ffmpeg=None):
    directory = bin_dir(name, root)
    output = os.path.abspath(root or _output_root())
    files = [
        (FINAL_PICK + str(f)[len(FINAL_PICK):].replace("\\", "/"))
        if str(f).startswith(FINAL_PICK) else os.path.basename(str(f))
        for f in files or []
    ]
    if not files:
        raise ValueError("choose at least one clip")
    ffmpeg = ffmpeg or find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg was not found (install ffmpeg or imageio-ffmpeg)")
    with _lock(directory):
        data = _read(directory)
        known = {c["file"] for c in data["clips"]}
        finals = {FINAL_PICK + str(f.get("path") or "") for f in data["finals"]}
        missing = [f for f in files if f not in known and f not in finals]
        missing += [f for f in files if f in finals and not os.path.isfile(os.path.join(output, f[len(FINAL_PICK):]))]
        if missing:
            raise FileNotFoundError("not in the bin: " + ", ".join(missing))
        paths = [
            os.path.join(output, f[len(FINAL_PICK):]) if f in finals else os.path.join(directory, CLIPS, f)
            for f in files
        ]
        base = expand_name(final_name)
        target = os.path.join(directory, base + ".mp4")
        suffix = 2
        while os.path.exists(target):
            target = os.path.join(directory, f"{base}_{suffix}.mp4")
            suffix += 1
        method = join(paths, target, ffmpeg)
        newest = sorted(((os.path.getmtime(p), p) for p in paths if os.path.isfile(p)), reverse=True)
        tags = next((t for t in (clip_metadata(p) for _, p in newest) if t.get("workflow")), None)
        try:
            if tags and embed_metadata(target, tags, ffmpeg):
                method += " · workflow embedded"
        except Exception as exc:
            method += f" · workflow NOT embedded ({str(exc).splitlines()[0][:120]})"
        final_info = probe(target) or {}
        by_clip = {c["file"]: c for c in data["clips"]}
        by_final = {FINAL_PICK + str(f.get("path") or ""): f for f in data["finals"]}
        prompts = []
        for f in files:
            if f in by_final:
                prompts += by_final[f].get("prompts") or [{"clip": os.path.basename(f), "prompt": ""}]
            else:
                clip = by_clip.get(f, {})
                prompts.append({"clip": f, "prompt": clip.get("prompt", ""), "continue": bool(clip.get("continue"))})
        if any(p.get("prompt") for p in prompts):
            try:
                with open(os.path.splitext(target)[0] + ".prompts.txt", "w", encoding="utf-8") as handle:
                    handle.write(prompts_text(prompts))
            except OSError:
                pass
        deleted, kept = 0, []
        for clip in data["clips"]:
            _drop_continuation(os.path.join(directory, CLIPS, clip["file"]))
            try:
                os.unlink(os.path.join(directory, CLIPS, clip["file"]))
                deleted += 1
            except FileNotFoundError:
                deleted += 1
            except OSError:
                kept.append(clip)
        relative = os.path.relpath(target, output).replace("\\", "/")
        data["clips"] = kept
        data["finals"].append({
            "path": relative,
            "made": datetime.now().isoformat(timespec="seconds"),
            "clips": files,
            "duration": final_info.get("duration", 0),
            "method": method,
            "prompts": prompts,
        })
        _write(directory, data)
        return {
            "path": target,
            "relative": relative,
            "method": method,
            "joined": len(files),
            "deleted": deleted,
            "not_deleted": [c["file"] for c in kept],
            "duration": final_info.get("duration", 0),
        }


class SimpleMagi2ClipBin:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
            "required": {
                "bin_name": ("STRING", {
                    "default": "Magi2_Studio/Clip_Bin",
                    "tooltip": "Folder inside ComfyUI's output where MAGI-2 clips are kept.",
                }),
                "final_name": ("STRING", {
                    "default": "Final_%date:yyyy-MM-dd_HH-mm-ss%",
                    "tooltip": "Name of the joined final video. Date tokens are supported.",
                }),
            },
            "optional": {
                "video_path": ("STRING", {
                    "forceInput": True,
                    "tooltip": "Connect video_path from Simple MAGI-2 Finish Clip or Assemble Final Video.",
                }),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "collect"
    OUTPUT_NODE = True
    CATEGORY = "MAGI-2/Simple Chain"
    DESCRIPTION = (
        "Keeps every MAGI-2 clip you make, shows them with players, and joins the picked clips "
        "in the order selected into one final MP4."
    )

    @classmethod
    def IS_CHANGED(cls, *args, **kwargs):
        return float("NaN")

    def collect(self, bin_name, final_name, video_path=None, prompt=None, extra_pnginfo=None):
        note = ""
        if video_path:
            clip = add_clip(
                bin_name, video_path, chosen=chat_choice(), metadata=run_metadata(prompt, extra_pnginfo)
            )
            note = f"added {clip['file']}" if clip else "already in the bin"
        state = listing(bin_name)
        state["note"] = note
        return {"ui": {"magi2bin": [state]}}


def _register_routes():
    try:
        from aiohttp import web
        from server import PromptServer
        routes = PromptServer.instance.routes
    except Exception:
        return
    import asyncio

    async def body(request):
        try:
            data = await request.json()
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    @routes.get("/simple_magi2/clip_bin/list")
    async def _list(request):
        try:
            return web.json_response({"ok": True, **listing(request.query.get("bin", ""))})
        except Exception as error:
            return web.json_response({"ok": False, "error": str(error)})

    @routes.post("/simple_magi2/clip_bin/delete")
    async def _delete(request):
        data = await body(request)
        try:
            delete_clip(data.get("bin", ""), data.get("file", ""))
            return web.json_response({"ok": True, **listing(data.get("bin", ""))})
        except Exception as error:
            return web.json_response({"ok": False, "error": str(error)})

    @routes.post("/simple_magi2/clip_bin/assemble")
    async def _assemble(request):
        data = await body(request)
        try:
            result = await asyncio.get_running_loop().run_in_executor(
                None, assemble, data.get("bin", ""), data.get("files") or [], data.get("name", "")
            )
            return web.json_response({"ok": True, "result": result, **listing(data.get("bin", ""))})
        except Exception as error:
            return web.json_response({"ok": False, "error": f"{type(error).__name__}: {error}"})


_register_routes()

NODE_CLASS_MAPPINGS = {"SimpleMagi2ClipBin": SimpleMagi2ClipBin}
NODE_DISPLAY_NAME_MAPPINGS = {"SimpleMagi2ClipBin": "Simple MAGI-2 Clip Bin (Preview & Pick)"}