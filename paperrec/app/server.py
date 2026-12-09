"""Flask web UI + JSON API.

    python -m paperrec.app.server --config configs/synthetic.yaml --port 8000
"""
from __future__ import annotations

import argparse

from flask import Flask, jsonify, render_template, request

from ..config import load_config
from .service import RecService


def create_app(service: RecService) -> Flask:
    app = Flask(__name__, template_folder="templates")

    @app.get("/")
    def index():
        return render_template("index.html", info=service.info())

    @app.get("/api/info")
    def info():
        return jsonify(service.info())

    @app.get("/api/search")
    def search():
        return jsonify(service.search(request.args.get("q", "")))

    @app.get("/api/sample")
    def sample():
        return jsonify(service.sample_query(request.args.get("seed", type=int)))

    @app.post("/api/recommend")
    def recommend():
        b = request.get_json(force=True)
        try:
            return jsonify(service.recommend(b.get("title", ""), b.get("abstract", ""), b.get("seeds", []),
                                             b.get("method", "hybrid_linear"), int(b.get("n", 10))))
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/synthetic.yaml")
    ap.add_argument("--weights", default=None, help="summary.json produced by the experiment (tuned weights)")
    ap.add_argument("--port", type=int, default=8000); ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    svc = RecService(load_config(a.config), a.weights)
    create_app(svc).run(host=a.host, port=a.port, debug=False)


if __name__ == "__main__":
    main()
