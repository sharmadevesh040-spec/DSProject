"""EXIF, PNG chunk, and C2PA Content Credentials metadata forensics module.

Uses ``exifread`` for camera/software/timestamp inspection, Pillow ``info`` for
PNG generative-AI prompt chunks, and ``c2pa-python`` for cryptographic Content
Credentials verification.
"""

from __future__ import annotations

import io
import json
import logging
import mimetypes
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import c2pa
import exifread
from PIL import Image

from modules.config import load_config
from modules.schema import ModuleResult, make_module_result

logger = logging.getLogger(__name__)

ImageInput = str | Path | Image.Image

_EXIF_DATE_FORMATS = (
    "%Y:%m:%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y:%m:%d %H:%M",
    "%Y-%m-%dT%H:%M:%S",
)


def _parse_exif_datetime(raw: str | None) -> datetime | None:
    """Parse common EXIF timestamp formats into a naive ``datetime``."""
    if not raw:
        return None
    cleaned = str(raw).strip().split("+")[0].split("Z")[0].strip()
    for fmt in _EXIF_DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            continue
    return None


class MetadataAnalyzer:
    """Rule-based EXIF, PNG-text, and C2PA metadata provenance analyzer."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Initialize metadata keywords and thresholds from ``config.yaml``."""
        self.config = config or load_config()
        meta_cfg = self.config.get("metadata", {})
        self.editing_keywords: list[str] = [
            str(k).lower()
            for k in meta_cfg.get(
                "editing_software_keywords",
                ["photoshop", "gimp", "lightroom", "snapseed", "picsart", "canva", "illustrator", "affinity"],
            )
        ]
        self.ai_keywords: list[str] = [
            str(k).lower()
            for k in meta_cfg.get(
                "ai_generator_keywords",
                ["midjourney", "stable diffusion", "dall-e", "comfyui", "automatic1111", "novelai", "firefly"],
            )
        ]
        self.thresholds: dict[str, float] = meta_cfg.get(
            "thresholds",
            {"suspicious": 0.50},
        )

    @staticmethod
    def _guess_mime_type(image: ImageInput, pil_format: str | None = None) -> str:
        """Infer a MIME type for ``c2pa.Reader``."""
        if isinstance(image, (str, Path)):
            mime, _ = mimetypes.guess_type(str(image))
            if mime:
                return mime
        fmt = (pil_format or "JPEG").lower()
        if fmt == "jpg":
            fmt = "jpeg"
        return f"image/{fmt}"

    def _extract_exif_and_png_info(
        self,
        image: ImageInput,
    ) -> tuple[dict[str, str], dict[str, str], bool, str | None]:
        """Extract EXIF tags via ``exifread`` and text chunks via Pillow."""
        exif_tags: dict[str, str] = {}
        png_text: dict[str, str] = {}
        in_memory_limited = False
        pil_format: str | None = None

        if isinstance(image, (str, Path)):
            path = Path(image)
            with path.open("rb") as fh:
                raw_tags = exifread.process_file(fh, details=False)
            for k, v in raw_tags.items():
                if not str(k).startswith("JPEGThumbnail"):
                    exif_tags[str(k)] = str(v).strip()
            with Image.open(path) as img:
                pil_format = img.format
                for k, v in (img.info or {}).items():
                    if k != "exif" and isinstance(v, (str, bytes)):
                        text_val = v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else v
                        png_text[str(k)] = text_val[:500]
        else:
            pil_format = image.format
            for k, v in (image.info or {}).items():
                if k == "exif" and isinstance(v, bytes):
                    raw_tags = exifread.process_file(io.BytesIO(v), details=False)
                    for tk, tv in raw_tags.items():
                        if not str(tk).startswith("JPEGThumbnail"):
                            exif_tags[str(tk)] = str(tv).strip()
                elif isinstance(v, (str, bytes)):
                    text_val = v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else v
                    png_text[str(k)] = text_val[:500]
            if not exif_tags and not image.info.get("exif"):
                # Also check Pillow's getexif() for in-memory constructed images
                pil_exif = image.getexif()
                if pil_exif:
                    from PIL.ExifTags import TAGS

                    for tag_id, val in pil_exif.items():
                        tag_name = TAGS.get(tag_id, str(tag_id))
                        exif_tags[f"EXIF {tag_name}"] = str(val).strip()
                else:
                    in_memory_limited = True

        return exif_tags, png_text, in_memory_limited, pil_format

    def _inspect_c2pa(self, image: ImageInput, pil_format: str | None) -> dict[str, Any]:
        """Inspect embedded C2PA Content Credentials using ``c2pa-python``."""
        result: dict[str, Any] = {
            "has_manifest": False,
            "is_valid": None,
            "validation_state": None,
            "claim_generator": None,
            "digital_source_types": [],
            "actions": [],
            "status": "none",
        }

        reader: c2pa.Reader | None = None
        try:
            if isinstance(image, (str, Path)):
                reader = c2pa.Reader(str(image))
            else:
                buf = io.BytesIO()
                save_fmt = pil_format if pil_format in {"JPEG", "PNG", "WEBP", "TIFF"} else "PNG"
                image.save(buf, format=save_fmt)
                buf.seek(0)
                mime = self._guess_mime_type(image, save_fmt)
                reader = c2pa.Reader(mime, stream=buf)

            result["has_manifest"] = True
            result["status"] = "present"
            result["is_valid"] = bool(reader.is_valid())
            try:
                val_state = reader.get_validation_state()
                result["validation_state"] = str(val_state)
            except Exception:
                result["validation_state"] = None

            manifest_data = json.loads(reader.json())
            active_id = manifest_data.get("active_manifest")
            manifests = manifest_data.get("manifests", {})
            active = manifests.get(active_id, {}) if active_id else {}
            if not active and manifests:
                active = next(iter(manifests.values()))

            result["claim_generator"] = active.get("claim_generator") or active.get("claim_generator_info")
            for assertion in active.get("assertions", []):
                label = str(assertion.get("label", ""))
                data = assertion.get("data", {})
                if "actions" in label and isinstance(data, dict):
                    for act in data.get("actions", []):
                        action_name = act.get("action")
                        if action_name:
                            result["actions"].append(str(action_name))
                        dst = act.get("digitalSourceType")
                        if dst:
                            result["digital_source_types"].append(str(dst))
        except c2pa.C2paError.ManifestNotFound:
            result["status"] = "no_manifest"
        except c2pa.C2paError.NotSupported:
            result["status"] = "unsupported_format"
        except c2pa.C2paError as exc:
            logger.debug("C2PA inspection warning: %s", exc)
            result["status"] = f"c2pa_error:{type(exc).__name__}"
        except Exception as exc:
            logger.debug("Unexpected C2PA error: %s", exc)
            result["status"] = f"error:{type(exc).__name__}"
        finally:
            if reader is not None:
                try:
                    reader.close()
                except Exception:
                    pass

        return result

    def analyze(self, image: ImageInput) -> ModuleResult:
        """Analyze EXIF, PNG metadata, and C2PA manifest returning ``{score, flags, evidence}``."""
        t0 = time.perf_counter()
        exif_tags, png_text, in_memory_limited, pil_format = self._extract_exif_and_png_info(image)
        c2pa_info = self._inspect_c2pa(image, pil_format)

        flags: list[str] = []
        risk = 0.0

        # 1) EXIF presence and camera hardware fields
        make = exif_tags.get("Image Make") or exif_tags.get("EXIF Make")
        model = exif_tags.get("Image Model") or exif_tags.get("EXIF Model")
        has_gps = any(k.startswith("GPS ") for k in exif_tags)

        if not exif_tags:
            flags.append("MISSING_EXIF")
            risk += 0.30
        elif not make and not model:
            flags.append("MISSING_CAMERA_MAKE_MODEL")
            risk += 0.15

        if in_memory_limited:
            flags.append("IN_MEMORY_IMAGE_LIMITED_METADATA")

        # 2) Software & AI-generator tag matching (EXIF Software + PNG text chunks)
        software_sources = {
            k: v
            for k, v in exif_tags.items()
            if any(token in k.lower() for token in ("software", "artist", "comment", "description"))
        }
        for k, v in png_text.items():
            software_sources[f"PNG:{k}"] = v

        combined_meta_text = " | ".join(f"{k}={v}" for k, v in software_sources.items()).lower()
        matched_editors = [kw for kw in self.editing_keywords if kw in combined_meta_text]
        matched_ai = [kw for kw in self.ai_keywords if kw in combined_meta_text]

        # Stable Diffusion / Automatic1111 PNG parameter blocks often contain "Steps:" + "Sampler:"
        if "parameters" in {k.lower() for k in png_text} and (
            "steps:" in combined_meta_text or "cfg scale:" in combined_meta_text
        ):
            if "stable diffusion" not in matched_ai:
                matched_ai.append("sd_generation_parameters")

        if matched_editors:
            flags.append("EDITING_SOFTWARE_DETECTED")
            risk += 0.35
        if matched_ai:
            flags.append("AI_GENERATOR_METADATA_DETECTED")
            risk += 0.55

        # 3) Timestamp consistency checks
        dt_orig_raw = exif_tags.get("EXIF DateTimeOriginal") or exif_tags.get("Image DateTimeOriginal")
        dt_dig_raw = exif_tags.get("EXIF DateTimeDigitized")
        dt_file_raw = exif_tags.get("Image DateTime") or exif_tags.get("EXIF DateTime")

        dt_orig = _parse_exif_datetime(dt_orig_raw)
        dt_dig = _parse_exif_datetime(dt_dig_raw)
        dt_file = _parse_exif_datetime(dt_file_raw)
        now_buffer = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(days=1)

        date_anomalies: list[str] = []
        if dt_orig and dt_file and dt_file < dt_orig - timedelta(seconds=60):
            date_anomalies.append("file_datetime_before_original")
        if dt_orig and dt_dig and abs((dt_dig - dt_orig).total_seconds()) > 60:
            date_anomalies.append("digitized_differs_from_original")
        for label, dt_val in (("original", dt_orig), ("digitized", dt_dig), ("file", dt_file)):
            if dt_val and dt_val > now_buffer:
                date_anomalies.append(f"{label}_datetime_in_future")

        if date_anomalies:
            flags.append("INCONSISTENT_EXIF_DATES")
            risk += 0.30

        # 4) C2PA provenance rules
        if c2pa_info["has_manifest"]:
            dst_joined = " ".join(c2pa_info["digital_source_types"]).lower()
            actions_joined = " ".join(c2pa_info["actions"]).lower()

            if c2pa_info["is_valid"] is False:
                flags.append("C2PA_VALIDATION_FAILED")
                risk += 0.60
            elif "trainedalgorithmicmedia" in dst_joined or "algorithmic" in dst_joined:
                flags.append("C2PA_AI_GENERATED_ASSERTION")
                risk += 0.50
            elif "edited" in actions_joined or "placed" in actions_joined or "cropped" in actions_joined:
                flags.append("C2PA_EDITED_ACTION_RECORDED")
                risk += 0.20
            elif c2pa_info["is_valid"] is True and "digitalcapture" in dst_joined:
                flags.append("C2PA_VALID_AUTHENTIC_PROVENANCE")
                risk = max(0.0, risk - 0.25)
            elif c2pa_info["is_valid"] is True:
                flags.append("C2PA_VALID_MANIFEST")
                risk = max(0.0, risk - 0.15)
        else:
            flags.append("NO_C2PA_MANIFEST")
            risk += 0.08

        score = float(min(1.0, max(0.0, risk)))
        susp_th = float(self.thresholds.get("suspicious", 0.50))
        if score >= susp_th:
            flags.append("SUSPICIOUS_METADATA")

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return make_module_result(
            score=score,
            flags=flags,
            evidence={
                "exif_present": bool(exif_tags),
                "exif_tag_count": len(exif_tags),
                "camera_make": make,
                "camera_model": model,
                "has_gps": has_gps,
                "software_tags": software_sources,
                "matched_editing_software": matched_editors,
                "matched_ai_generators": matched_ai,
                "timestamps": {
                    "DateTimeOriginal": dt_orig_raw,
                    "DateTimeDigitized": dt_dig_raw,
                    "DateTime": dt_file_raw,
                    "anomalies": date_anomalies,
                },
                "c2pa": c2pa_info,
                "analysis_time_ms": elapsed_ms,
            },
        )


def analyze_metadata(image: ImageInput, config: dict[str, Any] | None = None) -> ModuleResult:
    """Functional wrapper returning ``{score, flags, evidence}`` for metadata analysis."""
    return MetadataAnalyzer(config).analyze(image)
