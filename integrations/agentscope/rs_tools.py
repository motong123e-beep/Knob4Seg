"""Remote-sensing tools for AgentScope 1.0.

Thin wrappers: the agent framework owns planning and memory, this file owns
model calls and deterministic GIS math. All functions return a JSON-serialisable
dict with a ``status`` field so the planner can retry on failure.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import requests


class ServiceClient:
    def __init__(self, base_url: str, timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def post(self, path: str, payload: dict) -> dict:
        try:
            r = requests.post(self.base_url + path, json=payload, timeout=self.timeout)
            r.raise_for_status()
            return {"status": "ok", "data": r.json()}
        except Exception as exc:  # noqa: BLE001 - surface to the planner
            return {"status": "error", "error": str(exc)}


def image_metadata(image_id: str, catalog: str | Path) -> dict:
    """Look up GSD, CRS, extent, bands and acquisition time from a JSON catalog."""
    data = json.loads(Path(catalog).read_text(encoding="utf-8"))
    item = data.get(image_id)
    if item is None:
        return {"status": "error", "error": f"unknown image: {image_id}"}
    return {"status": "ok", "data": item}


def segment(client: ServiceClient, image_path: str, instruction: str, tau: float = 0.5) -> dict:
    """Call Knob4Seg. ``tau`` is the boundary threshold exposed as a tool parameter."""
    return client.post("/segment", {"image": image_path, "instruction": instruction, "tau": tau})


def vqa(client: ServiceClient, image_path: str, question: str) -> dict:
    return client.post("/vqa", {"image": image_path, "question": question})


def detect(client: ServiceClient, image_path: str, category: str) -> dict:
    return client.post("/detect", {"image": image_path, "category": category})


def gis_area(pixel_area: float, gsd_m: float, count: int) -> dict:
    """Area of ``count`` pixels in m² (pixel_area = pixels per cell, usually 1)."""
    area = count * pixel_area * gsd_m * gsd_m
    return {"status": "ok", "data": {"area_m2": area, "area_km2": area / 1e6}}


def gis_buffer(area_m2: float, distance_m: float) -> dict:
    """Approximate buffer area for a compact region: A + P·d + πd².

    P is approximated from an equal-area circle; good enough for a first-order
    estimate, and clearly documented as an approximation.
    """
    radius = math.sqrt(area_m2 / math.pi)
    buffered = math.pi * (radius + distance_m) ** 2
    return {"status": "ok", "data": {"area_m2": buffered, "delta_m2": buffered - area_m2}}


TOOLS = [
    {"name": "image_metadata", "fn": image_metadata},
    {"name": "vqa", "fn": vqa},
    {"name": "detect", "fn": detect},
    {"name": "segment", "fn": segment},
    {"name": "gis_area", "fn": gis_area},
    {"name": "gis_buffer", "fn": gis_buffer},
]
