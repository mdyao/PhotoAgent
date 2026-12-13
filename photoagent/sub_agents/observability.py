"""
Lightweight observability + cost budget for PhotoAgent.

- ``configure_logging``: optional ``structlog`` JSON logging（缺包时回退到 stdlib logging）
- ``ExperimentTracker``: 统一 W&B / TensorBoard / no-op 后端（缺包自动降级）
- ``CostBudget``: per-tier 费用预算，超出抛 ``CostBudgetExceeded`` 或仅警告
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------------

def configure_logging(
    level: str = "INFO",
    *,
    use_structlog: bool = True,
    json_console: bool = False,
) -> None:
    """配置全局 logging（structlog JSON 优先，缺包回退 stdlib）。"""
    lvl = getattr(logging, str(level).upper(), logging.INFO)
    logging.basicConfig(level=lvl, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
    if not use_structlog:
        return
    try:
        import structlog
    except ImportError:
        logger.debug("structlog 未安装，沿用 stdlib logging")
        return

    processors = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
    ]
    if json_console:
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer())
    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(lvl),
        cache_logger_on_first_use=True,
    )


def setup_logging_from_config(
    config: Optional[Dict[str, Any]] = None,
    *,
    verbose: bool = False,
) -> None:
    """
    根据 ``observability`` 段配置全局日志（agent / CLI 入口调用）。

    - ``use_structlog: true`` — 启用 structlog（缺包则回退 stdlib）
    - ``json_console: true`` — structlog 使用 JSON 行输出
    - ``log_level`` — DEBUG / INFO / WARNING（``verbose`` 为 true 时强制 DEBUG）
    """
    cfg = config if isinstance(config, dict) else {}
    obs = cfg.get("observability") or {}
    if not isinstance(obs, dict):
        obs = {}
    level = "DEBUG" if verbose else str(obs.get("log_level") or "INFO")
    use_structlog = bool(obs.get("use_structlog", False))
    if not use_structlog:
        logging.basicConfig(
            level=getattr(logging, str(level).upper(), logging.INFO),
            format="%(asctime)s %(levelname)s %(name)s | %(message)s",
            force=True,
        )
        return
    configure_logging(
        level,
        use_structlog=True,
        json_console=bool(obs.get("json_console", False)),
    )


# ----------------------------------------------------------------------------
# Experiment tracker
# ----------------------------------------------------------------------------

class ExperimentTracker:
    """统一 backend：``wandb`` / ``tensorboard`` / ``noop``。"""

    def __init__(
        self,
        backend: str = "noop",
        *,
        project: str = "photoagent",
        run_name: Optional[str] = None,
        log_dir: str = "runs",
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.backend = backend
        self._wandb_run = None
        self._tb_writer = None
        self._step = 0

        if backend == "wandb":
            try:
                import wandb

                self._wandb_run = wandb.init(
                    project=project, name=run_name, config=config or {}, reinit=True
                )
            except Exception as e:
                logger.warning(f"[Tracker] wandb 不可用，回退 noop: {e}")
                self.backend = "noop"
        elif backend == "tensorboard":
            try:
                from torch.utils.tensorboard import SummaryWriter

                os.makedirs(log_dir, exist_ok=True)
                self._tb_writer = SummaryWriter(log_dir=log_dir)
            except Exception as e:
                logger.warning(f"[Tracker] tensorboard 不可用，回退 noop: {e}")
                self.backend = "noop"

    def log(self, metrics: Dict[str, Any], *, step: Optional[int] = None) -> None:
        if step is not None:
            self._step = step
        else:
            self._step += 1
        if self.backend == "wandb" and self._wandb_run is not None:
            self._wandb_run.log(metrics, step=self._step)
        elif self.backend == "tensorboard" and self._tb_writer is not None:
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    self._tb_writer.add_scalar(k, v, self._step)

    def close(self) -> None:
        if self._wandb_run is not None:
            try:
                self._wandb_run.finish()
            except Exception:
                pass
        if self._tb_writer is not None:
            try:
                self._tb_writer.flush()
                self._tb_writer.close()
            except Exception:
                pass


# ----------------------------------------------------------------------------
# Cost budget
# ----------------------------------------------------------------------------

class CostBudgetExceeded(RuntimeError):
    """累计费用超过预算时抛出。"""


class DPOLogger:
    """M3.3：把 (image_path, instruction, chosen, rejected) 写到 dpo_dataset.jsonl。"""

    def __init__(self, path: str):
        self.path = path
        d = os.path.dirname(self.path)
        if d:
            os.makedirs(d, exist_ok=True)

    def log_pair(
        self,
        instruction: str,
        chosen: Dict[str, Any],
        rejected: Dict[str, Any],
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        import json
        import time as _t

        record = {
            "ts": _t.time(),
            "instruction": instruction or "",
            "chosen": dict(chosen or {}),
            "rejected": dict(rejected or {}),
            "meta": dict(meta or {}),
        }
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.debug(f"[DPOLogger] write failed: {e}")


@dataclass
class CostBudget:
    """简单的费用预算累加器。

    - ``per_call``: dict[name -> price]，调用 ``charge(name)`` 累加
    - ``hard_cap``: 累计超过此值则 ``charge`` 抛 ``CostBudgetExceeded``
    - ``warn_after``: 超过此值仅 logger.warning，不抛错
    """

    per_call: Dict[str, float] = field(default_factory=dict)
    hard_cap: Optional[float] = None
    warn_after: Optional[float] = None
    spent: float = 0.0
    counts: Dict[str, int] = field(default_factory=dict)
    _warned: bool = False

    def charge(self, name: str, *, multiplier: float = 1.0) -> float:
        price = float(self.per_call.get(name, 0.0)) * multiplier
        self.spent += price
        self.counts[name] = self.counts.get(name, 0) + 1
        if self.warn_after is not None and self.spent > self.warn_after and not self._warned:
            logger.warning(
                f"[CostBudget] spent ${self.spent:.4f} 超过软上限 ${self.warn_after:.4f}"
            )
            self._warned = True
        if self.hard_cap is not None and self.spent > self.hard_cap:
            raise CostBudgetExceeded(
                f"累计费用 ${self.spent:.4f} 超过硬上限 ${self.hard_cap:.4f}"
            )
        return self.spent

    def snapshot(self) -> Dict[str, Any]:
        return {
            "spent": self.spent,
            "hard_cap": self.hard_cap,
            "warn_after": self.warn_after,
            "counts": dict(self.counts),
        }
