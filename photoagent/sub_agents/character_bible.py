"""
Character Bible — 项目级角色 / 风格参考图库。

与 ``EpisodicMemory`` 不同：Bible 按项目持久化主体、风格与身份参考图，
供风格一致性评估及后续支持参考条件的编辑器使用。

每个 ``project_id`` 独立持久化到 JSON：

    {
      "project_id": "user-1234/character-A",
      "references": [
        {
          "id": "ref-0",
          "image_path": "/abs/path/0.png",
          "caption": "main character, blue jacket",
          "kind": "subject",
          "weight": 1.0
        },
        ...
      ]
    }
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class CharacterReference:
    """一个参考条目。``kind`` 决定下游模型字段。"""

    id: str
    image_path: str
    caption: str = ""
    kind: str = "subject"      # subject | style | identity
    weight: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "image_path": self.image_path,
            "caption": self.caption,
            "kind": self.kind,
            "weight": self.weight,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CharacterReference":
        return cls(
            id=str(d.get("id", "")),
            image_path=str(d.get("image_path", "")),
            caption=str(d.get("caption", "")),
            kind=str(d.get("kind", "subject")),
            weight=float(d.get("weight", 1.0)),
            metadata=dict(d.get("metadata", {})),
        )


class CharacterBible:
    """每个 ``project_id`` 维护一组参考图。多线程安全。"""

    def __init__(self, project_id: str, store_path: Optional[str] = None):
        self.project_id = project_id
        self.store_path = store_path
        self.references: List[CharacterReference] = []
        self._lock = threading.RLock()
        self._load()

    # ---------- persistence ----------

    def _load(self) -> None:
        if not self.store_path or not os.path.exists(self.store_path):
            return
        try:
            with open(self.store_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            refs = data.get("references", [])
            if isinstance(refs, list):
                self.references = [
                    CharacterReference.from_dict(r) for r in refs if isinstance(r, dict)
                ]
            logger.info(f"[CharacterBible] {self.project_id}: loaded {len(self.references)} refs")
        except Exception as e:
            logger.warning(f"[CharacterBible] failed to load {self.store_path}: {e}")

    def save(self) -> None:
        if not self.store_path:
            return
        with self._lock:
            payload = {
                "project_id": self.project_id,
                "references": [r.to_dict() for r in self.references],
            }
        try:
            d = os.path.dirname(self.store_path)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(self.store_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning(f"[CharacterBible] failed to save: {e}")

    # ---------- references ----------

    def add_reference(
        self,
        image: Any,
        caption: str = "",
        kind: str = "subject",
        weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """添加一个参考图。``image`` 可以是路径或 ``PIL.Image``。"""
        if isinstance(image, Image.Image):
            if not self.store_path:
                raise RuntimeError("store_path required to persist a PIL.Image reference")
            base = os.path.dirname(self.store_path) or "."
            os.makedirs(base, exist_ok=True)
            new_id = f"ref-{len(self.references):04d}"
            path = os.path.join(base, f"{self.project_id.replace('/','_')}_{new_id}.png")
            image.convert("RGB").save(path)
        else:
            path = str(image)
            new_id = f"ref-{len(self.references):04d}"
        ref = CharacterReference(
            id=new_id,
            image_path=path,
            caption=caption,
            kind=kind,
            weight=float(weight),
            metadata=dict(metadata or {}),
        )
        with self._lock:
            self.references.append(ref)
        return new_id

    def remove_reference(self, ref_id: str) -> bool:
        with self._lock:
            n = len(self.references)
            self.references = [r for r in self.references if r.id != ref_id]
            return len(self.references) < n

    def list_references(self) -> List[CharacterReference]:
        with self._lock:
            return list(self.references)

    def first_style_reference_image(self) -> Optional[Image.Image]:
        """返回第一张 ``style`` 类参考图（供 ``style_consistency`` 评估器使用）。"""
        for r in self.list_references():
            if r.kind == "style" and r.image_path and os.path.exists(r.image_path):
                try:
                    with Image.open(r.image_path) as image:
                        return image.convert("RGB")
                except Exception:
                    continue
        for r in self.list_references():
            if r.image_path and os.path.exists(r.image_path):
                try:
                    with Image.open(r.image_path) as image:
                        return image.convert("RGB")
                except Exception:
                    continue
        return None
