"""FastAPI HTTP server for the BCI State Server.

Endpoints:
    GET  /state     - Returns current BCIState wrapped in state_response
    GET  /health    - Returns server health status
    GET  /dashboard - Real-time brain state visualization (HTML)
    WS   /ws        - WebSocket endpoint for real-time BCI state streaming
    GET  /ws/info   - WebSocket connection info for monitoring
"""

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field


class EventInput(BaseModel):
    """Request body for POST /sessions/{id}/events."""

    timestamp_unix_ms: int
    event_type: str = Field(min_length=1, max_length=64)
    payload: dict | None = None


class ComplexityInput(BaseModel):
    """Request body for POST /analyze/complexity."""

    data: list[list[float]]
    sample_rate: int = Field(default=250, gt=0)


class ConnectivityInput(BaseModel):
    """Request body for POST /analyze/connectivity."""

    data: list[list[float]]
    sample_rate: int = Field(default=250, gt=0)
    channel_names: list[str]


class MicrostatesInput(BaseModel):
    """Request body for POST /analyze/microstates."""

    data: list[list[float]]
    k: int = Field(default=4, ge=1, le=8)


class IcaInput(BaseModel):
    """Request body for POST /preprocess/ica."""

    data: list[list[float]]
    n_components: int = Field(default=3, ge=1)
    kurtosis_threshold: float = Field(default=5.0, gt=0)


class AsrInput(BaseModel):
    """Request body for POST /preprocess/asr."""

    data: list[list[float]]
    cutoff: float = Field(default=5.0, gt=0)

from . import config
from .brainflow_reader import BCIReader
from .calibration import (
    CalibrationSession,
    VALID_PHASES,
    compute_baseline,
    evict_stale_sessions,
)
from .classifier import Classifier
from .models import (
    BCIStateModel,
    HealthResponse,
    StateResponse,
    WebhookInfo,
    WebhookRegistration,
)
from .pause_detector import PauseDetector
from .recorder import SessionRecorder
from .replayer import SessionReplayer
from .state_manager import StateManager
from .storage import Storage
from .trend_tracker import TrendTracker
from .webhook_manager import WebhookManager
from .ws_manager import WebSocketManager

logger = logging.getLogger(__name__)

# Module-level references set by create_app()
_state_manager: StateManager | None = None
_reader: BCIReader | None = None
_replayer: SessionReplayer | None = None
_recorder: SessionRecorder | None = None
_webhook_manager: WebhookManager | None = None
_ws_manager: WebSocketManager | None = None
_pause_detector: PauseDetector | None = None
_trend_tracker: TrendTracker | None = None
_storage: Storage | None = None
_calibration_sessions: dict[str, CalibrationSession] = {}
_start_time: float = 0.0


def create_app(
    synthetic: bool = True,
    recorder: SessionRecorder | None = None,
    replayer: SessionReplayer | None = None,
    state_manager: StateManager | None = None,
    classifier: Classifier | None = None,
    storage: Storage | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        synthetic: Whether to use BrainFlow synthetic board.
        recorder: Optional recorder to capture states during acquisition.
        replayer: Optional replayer to use instead of BrainFlow.
        state_manager: Optional pre-created StateManager (used by replayer).
        classifier: Optional classifier override. Defaults to HeuristicClassifier.

    Returns:
        Configured FastAPI app instance.
    """
    global _state_manager, _reader, _replayer, _recorder, _webhook_manager, _ws_manager, _pause_detector, _trend_tracker, _storage, _start_time

    _webhook_manager = WebhookManager()
    _ws_manager = WebSocketManager()
    _pause_detector = PauseDetector()
    _trend_tracker = TrendTracker()
    _storage = storage

    def _on_state_change(old_state, new_state):
        _webhook_manager.check_and_fire(old_state, new_state)

    def _on_state_update(state):
        """Broadcast every state update to WebSocket clients, feed the trend tracker, and fan out to any active calibration sessions."""
        if _trend_tracker is not None:
            _trend_tracker.update(state)
        for cal_session in list(_calibration_sessions.values()):
            cal_session.record(state)
        if _ws_manager is not None and _ws_manager.connection_count > 0:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(_ws_manager.broadcast(state))
            except RuntimeError:
                # No running event loop (e.g. called from a non-async thread).
                # Schedule on a new loop if needed -- but in practice the
                # FastAPI server loop will be running.
                pass

    if state_manager is not None:
        _state_manager = state_manager
        # Attach callbacks to pre-existing state manager
        _state_manager._on_state_change = _on_state_change
        _state_manager._on_state_update = _on_state_update
    else:
        _state_manager = StateManager(
            on_state_change=_on_state_change,
            on_state_update=_on_state_update,
        )

    _recorder = recorder
    _replayer = replayer

    if replayer is not None:
        # Replay mode: replayer already has a reference to the state_manager
        _reader = None
    else:
        _reader = BCIReader(
            state_manager=_state_manager, synthetic=synthetic, recorder=recorder,
            classifier=classifier, pause_detector=_pause_detector,
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        global _start_time
        _start_time = time.time()
        logger.info("Starting BCI Signal Processor...")
        if _recorder is not None:
            _recorder.start()
        if _replayer is not None:
            _replayer.start()
        elif _reader is not None:
            _reader.start()
        yield
        logger.info("Shutting down BCI Signal Processor...")
        if _replayer is not None:
            _replayer.stop()
        elif _reader is not None:
            _reader.stop()
        if _recorder is not None:
            _recorder.stop()
        if _webhook_manager is not None:
            _webhook_manager.shutdown()

    app = FastAPI(
        title="BCI State Server",
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS: locked down by default. Users can opt in via BCI_CORS_ORIGINS.
    if config.CORS_ORIGINS:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=config.CORS_ORIGINS,
            allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["*"],
        )

    _dashboard_path = Path(__file__).parent / "dashboard.html"

    @app.get("/trend")
    def get_trend() -> dict:
        """Return rolling-window brain state trends, cumulative fatigue, and flow probability."""
        if _trend_tracker is None:
            raise HTTPException(status_code=503, detail="Trend tracker not initialized")
        snap = _trend_tracker.get_trend()
        return {
            "attention_avg_1m": snap.attention_avg_1m,
            "attention_avg_10m": snap.attention_avg_10m,
            "cognitive_load_avg_1m": snap.cognitive_load_avg_1m,
            "cognitive_load_avg_10m": snap.cognitive_load_avg_10m,
            "cognitive_load_avg_1h": snap.cognitive_load_avg_1h,
            "fatigue_score": snap.fatigue_score,
            "fatigue_trend": snap.fatigue_trend,
            "flow_probability": snap.flow_probability,
            "sample_count": snap.sample_count,
        }

    # ─── Temporal comparison ─────────────────────────────────────────────

    @app.get("/metrics/compare")
    def get_metrics_compare(
        from_ms: int,
        to_ms: int,
        group_by: str = "day",
    ) -> dict:
        """Return aggregated metrics + bucketed history for a time range."""
        storage_ = _require_storage()
        try:
            return storage_.aggregate_by_range(
                from_ms=from_ms, to_ms=to_ms, group_by=group_by
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/metrics/focus-curve")
    def get_focus_curve(days: int = 7) -> dict:
        """Return a 24-hour focus curve averaged across the last `days` days."""
        storage_ = _require_storage()
        if days < 1:
            raise HTTPException(status_code=400, detail="days must be >= 1")
        return storage_.focus_curve(days=days)

    # ─── Calibration workflow ────────────────────────────────────────────

    def _sweep_calibration_sessions() -> None:
        """Evict calibration sessions idle longer than the configured TTL."""
        evicted = evict_stale_sessions(
            _calibration_sessions, config.CALIBRATION_SESSION_TTL_S
        )
        if evicted:
            logger.info(
                "Evicted %d stale calibration session(s): %s",
                len(evicted),
                evicted,
            )

    @app.post("/calibration/start")
    def calibration_start(body: dict) -> dict:
        _require_storage()
        _sweep_calibration_sessions()
        user_id = body.get("user_id")
        if not user_id:
            raise HTTPException(status_code=400, detail="user_id is required")
        if user_id in _calibration_sessions:
            logger.warning(
                "Overwriting existing calibration session for user %s", user_id
            )
        session = CalibrationSession(user_id=user_id)
        _calibration_sessions[user_id] = session
        return {"user_id": user_id, "current_phase": None}

    @app.post("/calibration/phase")
    def calibration_phase(body: dict) -> dict:
        _require_storage()
        _sweep_calibration_sessions()
        user_id = body.get("user_id")
        phase = body.get("phase")
        if not user_id:
            raise HTTPException(status_code=400, detail="user_id is required")
        cal_session = _calibration_sessions.get(user_id)
        if cal_session is None:
            raise HTTPException(
                status_code=404,
                detail=f"No active calibration session for user {user_id}",
            )
        try:
            cal_session.start_phase(phase)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return {"user_id": user_id, "current_phase": phase}

    @app.post("/calibration/finish")
    def calibration_finish(body: dict) -> dict:
        storage_ = _require_storage()
        _sweep_calibration_sessions()
        user_id = body.get("user_id")
        if not user_id:
            raise HTTPException(status_code=400, detail="user_id is required")
        cal_session = _calibration_sessions.pop(user_id, None)
        if cal_session is None:
            raise HTTPException(
                status_code=404,
                detail=f"No active calibration session for user {user_id}",
            )
        baseline = compute_baseline(cal_session)
        storage_.save_baseline(user_id, baseline)
        return {"user_id": user_id, "thresholds": baseline}

    @app.get("/calibration/{user_id}")
    def calibration_get(user_id: str) -> dict:
        storage_ = _require_storage()
        baseline = storage_.get_baseline(user_id)
        if baseline is None:
            raise HTTPException(
                status_code=404, detail=f"No baseline for user {user_id}"
            )
        return baseline

    # ─── Session metadata + event annotation API ────────────────────────

    def _require_storage() -> Storage:
        if _storage is None:
            raise HTTPException(
                status_code=503,
                detail="Persistence is not enabled. Pass storage= to create_app or set BCI_ENABLE_PERSISTENCE=true.",
            )
        return _storage

    def _require_session(storage_: Storage, session_id: str) -> dict:
        session = storage_.get_session(session_id)
        if session is None:
            raise HTTPException(
                status_code=404, detail=f"Session not found: {session_id}"
            )
        return session

    @app.get("/sessions/{session_id}/metadata")
    def get_session_metadata(session_id: str) -> dict:
        storage_ = _require_storage()
        session = _require_session(storage_, session_id)
        return {"session_id": session_id, "metadata": session["metadata"]}

    @app.post("/sessions/{session_id}/metadata")
    def post_session_metadata(session_id: str, metadata: dict) -> dict:
        storage_ = _require_storage()
        _require_session(storage_, session_id)
        storage_.update_session_metadata(session_id, metadata)
        return {"session_id": session_id, "metadata": metadata}

    @app.get("/sessions/{session_id}/events")
    def get_session_events(
        session_id: str,
        from_ms: int | None = None,
        to_ms: int | None = None,
        type: str | None = None,
    ) -> dict:
        storage_ = _require_storage()
        _require_session(storage_, session_id)
        events = storage_.query_events(
            session_id, from_ms=from_ms, to_ms=to_ms, event_type=type
        )
        return {"session_id": session_id, "events": events}

    @app.post("/sessions/{session_id}/events")
    def post_session_event(
        session_id: str,
        event: EventInput,
    ) -> dict:
        storage_ = _require_storage()
        _require_session(storage_, session_id)
        if event.timestamp_unix_ms < 0:
            raise HTTPException(
                status_code=400, detail="timestamp_unix_ms must be non-negative"
            )
        storage_.insert_event(
            session_id,
            timestamp_ms=event.timestamp_unix_ms,
            event_type=event.event_type,
            payload=event.payload,
        )
        return {
            "session_id": session_id,
            "event_type": event.event_type,
            "timestamp_unix_ms": event.timestamp_unix_ms,
        }

    # ─── On-demand DSP analysis (Phase 3 modules) ──────────────────────
    #
    # These endpoints expose the research-grade DSP modules
    # (complexity, connectivity, microstates, ICA, ASR) as POST endpoints
    # that accept a raw EEG window and return the analysis result. They
    # are NOT in the acquisition hot path - call them explicitly when
    # you need them.

    @app.post("/analyze/complexity")
    def analyze_complexity(body: ComplexityInput) -> dict:
        """Compute sample entropy, Hurst exponent, and Lempel-Ziv complexity."""
        import numpy as np

        from .complexity import compute_complexity_profile

        data = np.array(body.data, dtype=np.float64)
        if data.size == 0:
            raise HTTPException(status_code=400, detail="data must be non-empty")
        return compute_complexity_profile(data)

    @app.post("/analyze/connectivity")
    def analyze_connectivity(body: ConnectivityInput) -> dict:
        """Compute coherence and PLV across standard 10-20 network pairs."""
        import numpy as np

        from .connectivity import compute_connectivity_profile

        data = np.array(body.data, dtype=np.float64)
        if data.ndim != 2 or data.size == 0:
            raise HTTPException(status_code=400, detail="data must be a non-empty 2D array")
        if data.shape[0] != len(body.channel_names):
            raise HTTPException(
                status_code=400,
                detail=f"channel_names length ({len(body.channel_names)}) "
                f"does not match data channels ({data.shape[0]})",
            )
        profile = compute_connectivity_profile(
            data, body.channel_names, body.sample_rate
        )
        return {"profile": profile}

    @app.post("/analyze/microstates")
    def analyze_microstates(body: MicrostatesInput) -> dict:
        """Fit k-means microstates on topographies and return the summary."""
        import numpy as np

        from .microstates import MicrostateAnalyzer

        data = np.array(body.data, dtype=np.float64)
        try:
            analyzer = MicrostateAnalyzer(k=body.k)
            analyzer.fit(data)
            return analyzer.summarize(data)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/preprocess/ica")
    def preprocess_ica(body: IcaInput) -> dict:
        """Fit ICA on the input and return the cleaned reconstruction."""
        import numpy as np

        from .preprocessing import ICADenoiser

        data = np.array(body.data, dtype=np.float64)
        try:
            denoiser = ICADenoiser(
                n_components=body.n_components,
                kurtosis_threshold=body.kurtosis_threshold,
            )
            denoiser.fit(data)
            cleaned = denoiser.transform(data)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return {
            "cleaned": cleaned.tolist(),
            "bad_components": denoiser.bad_components,
        }

    @app.post("/preprocess/asr")
    def preprocess_asr(body: AsrInput) -> dict:
        """Fit ASR on the input (treated as baseline) and return cleaned signal."""
        import numpy as np

        from .preprocessing import ASRDenoiser

        data = np.array(body.data, dtype=np.float64)
        try:
            denoiser = ASRDenoiser(cutoff=body.cutoff)
            denoiser.fit(data)
            cleaned = denoiser.transform(data)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return {"cleaned": cleaned.tolist()}

    @app.get("/dashboard", response_class=HTMLResponse)
    def get_dashboard() -> HTMLResponse:
        """Serve the real-time brain state dashboard (static HTML)."""
        try:
            html = _dashboard_path.read_text(encoding="utf-8")
        except OSError:
            raise HTTPException(status_code=404, detail="Dashboard not found")
        return HTMLResponse(content=html)

    @app.get("/state", response_model=StateResponse)
    def get_state() -> StateResponse:
        """Return current BCI state (state_response schema)."""
        now_ms = int(time.time() * 1000)
        state = _state_manager.get_state()

        if state is None:
            return StateResponse(
                available=False,
                timestamp_unix_ms=now_ms,
                error="No BCI data received yet",
            )

        staleness = state.get("staleness_ms", 0)

        # If data is stale (>2s), mark signal quality as 0 and state as unknown
        if staleness > config.STALE_THRESHOLD_MS:
            state["signal_quality"] = 0.0
            state["state"] = {
                "primary": "unknown",
                "confidence": 0.0,
                "secondary": [],
            }
            state["natural_language_summary"] = (
                f"User brain state: UNKNOWN - BCI data is stale "
                f"({staleness}ms old), signal unreliable."
            )

        return StateResponse(
            available=True,
            timestamp_unix_ms=now_ms,
            bci_state=BCIStateModel(**state),
        )

    @app.get("/health", response_model=HealthResponse)
    def get_health() -> HealthResponse:
        """Return server health (health_response schema)."""
        now = time.time()
        uptime = now - _start_time if _start_time > 0 else 0.0
        last_update = _state_manager.last_update_ms
        device_connected = _state_manager.device_connected

        # Determine status
        if not device_connected or last_update is None:
            status = "no_signal"
        else:
            staleness_ms = int(now * 1000) - last_update
            state = _state_manager.get_state()
            sq = state.get("signal_quality", 0) if state else 0

            if staleness_ms > config.STALE_WARNING_MS or sq < 0.3:
                status = "degraded"
            else:
                status = "ok"

        return HealthResponse(
            status=status,
            uptime_seconds=round(uptime, 1),
            device_connected=device_connected,
            session_id=_state_manager.session_id,
            last_update_unix_ms=last_update,
        )

    @app.post("/webhooks")
    def register_webhook(body: WebhookRegistration) -> dict:
        """Register a new webhook for state-change notifications."""
        filters_dict = body.filters.model_dump(exclude_none=True) if body.filters else None
        wh_id = _webhook_manager.register(url=body.url, filters=filters_dict or None)
        return {"id": wh_id, "registered": True}

    @app.get("/webhooks")
    def list_webhooks() -> list[WebhookInfo]:
        """List all registered webhooks."""
        return [WebhookInfo(**wh) for wh in _webhook_manager.list()]

    @app.delete("/webhooks/{webhook_id}")
    def delete_webhook(webhook_id: str) -> dict:
        """Unregister a webhook by id."""
        removed = _webhook_manager.unregister(webhook_id)
        if not removed:
            raise HTTPException(status_code=404, detail="Webhook not found")
        return {"deleted": True}

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        """Accept a WebSocket connection and stream BCI state updates."""
        await _ws_manager.connect(ws)
        try:
            # Send the current state immediately on connect
            current = _state_manager.get_state()
            if current is not None:
                await ws.send_json(current)

            # Keep the connection alive -- wait for client messages (pings)
            while True:
                # recv with a timeout so we can detect disconnects
                await ws.receive_text()
        except WebSocketDisconnect:
            pass
        except Exception:
            logger.debug("WebSocket connection error", exc_info=True)
        finally:
            _ws_manager.disconnect(ws)

    @app.get("/pause")
    def get_pause_state() -> dict:
        """Return current pause detection state."""
        if _pause_detector is None:
            return {"paused": False, "reason": None, "since_ms": None}
        return {
            "paused": _pause_detector.is_paused,
            "reason": _pause_detector.pause_reason,
            "since_ms": _pause_detector.pause_since_ms,
        }

    @app.get("/ws/info")
    def ws_info() -> dict:
        """Return WebSocket connection info for monitoring."""
        return {"connections": _ws_manager.connection_count}

    return app
