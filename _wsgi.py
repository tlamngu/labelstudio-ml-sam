"""Label Studio ML Gunicorn and CLI entrypoint for Ultralytics FastSAM."""

from __future__ import annotations

import argparse
import json
import logging
import logging.config
import os
import threading

_LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

logging.config.dictConfig(
    {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "standard": {
                "format": "[%(asctime)s] [%(levelname)s] [%(name)s::%(funcName)s::%(lineno)d] %(message)s"
            }
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "level": _LOG_LEVEL,
                "stream": "ext://sys.stdout",
                "formatter": "standard",
            }
        },
        "root": {
            "level": _LOG_LEVEL,
            "handlers": ["console"],
            "propagate": True,
        },
    }
)

from label_studio_ml.api import init_app

from fastsam_engine import get_engine
from model import FastSAMModel

logger = logging.getLogger(__name__)
_DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")


def get_kwargs_from_config(config_path: str = _DEFAULT_CONFIG_PATH) -> dict:
    if not os.path.exists(config_path):
        return {}
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise TypeError(f"Expected JSON object in {config_path}")
    return config


def _warmup_engine_async() -> None:
    """Load FastSAMEngine inside the forked Gunicorn worker without touching master CUDA."""

    def _run() -> None:
        try:
            get_engine()
        except Exception:
            logger.exception("Background FastSAMEngine warmup failed")

    thread = threading.Thread(target=_run, name="fastsam-warmup", daemon=True)
    thread.start()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Label Studio FastSAM ML Backend")
    parser.add_argument("-p", "--port", dest="port", type=int, default=9090, help="Server port")
    parser.add_argument("--host", dest="host", type=str, default="0.0.0.0", help="Server host")
    parser.add_argument(
        "--kwargs",
        "--with",
        dest="kwargs",
        metavar="KEY=VAL",
        nargs="+",
        type=lambda kv: kv.split("=", 1),
        help="Additional LabelStudioMLBase model initialization kwargs",
    )
    parser.add_argument("-d", "--debug", dest="debug", action="store_true", help="Debug mode")
    parser.add_argument(
        "--log-level",
        dest="log_level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Logging level",
    )
    parser.add_argument(
        "--model-dir",
        dest="model_dir",
        default=os.path.dirname(__file__),
        help="Directory where models are stored",
    )
    parser.add_argument(
        "--check",
        dest="check",
        action="store_true",
        help="Validate model instance and warm up FastSAMEngine before launching server",
    )
    parser.add_argument(
        "--basic-auth-user",
        default=os.environ.get("ML_SERVER_BASIC_AUTH_USER"),
        help="Basic auth user",
    )
    parser.add_argument(
        "--basic-auth-pass",
        default=os.environ.get("ML_SERVER_BASIC_AUTH_PASS"),
        help="Basic auth pass",
    )
    args = parser.parse_args()

    if args.log_level:
        logging.root.setLevel(args.log_level)

    kwargs = get_kwargs_from_config()
    if args.kwargs:
        for key, val in args.kwargs:
            if val.isdigit():
                kwargs[key] = int(val)
            elif val.lower() == "true":
                kwargs[key] = True
            elif val.lower() == "false":
                kwargs[key] = False
            else:
                try:
                    kwargs[key] = float(val)
                except ValueError:
                    kwargs[key] = val

    if args.check:
        FastSAMModel(**kwargs)
        get_engine()

    app = init_app(
        model_class=FastSAMModel,
        basic_auth_user=args.basic_auth_user or os.getenv("BASIC_AUTH_USER"),
        basic_auth_pass=args.basic_auth_pass or os.getenv("BASIC_AUTH_PASS"),
    )
    app.run(host=args.host, port=args.port, debug=args.debug)
else:
    app = init_app(
        model_class=FastSAMModel,
        basic_auth_user=os.getenv("ML_SERVER_BASIC_AUTH_USER") or os.getenv("BASIC_AUTH_USER"),
        basic_auth_pass=os.getenv("ML_SERVER_BASIC_AUTH_PASS") or os.getenv("BASIC_AUTH_PASS"),
    )
    if (
        os.getenv("FASTSAM_WARMUP_ON_FORK", "true").lower() in ("1", "true", "yes")
        and hasattr(os, "register_at_fork")
    ):
        os.register_at_fork(after_in_child=_warmup_engine_async)
