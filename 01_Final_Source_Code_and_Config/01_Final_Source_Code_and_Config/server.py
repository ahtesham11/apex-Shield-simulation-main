"""
APEX-NAV Simulation Server — FastAPI + WebSocket backend.

Runs the UAV physics loop and streams state to the React frontend.
Accepts commands from the frontend: pause, resume, speed, restart, skip.

Hardened for reliability:
  - All physics steps wrapped in try/except (bad step → skip, don't crash)
  - JSON serialization wrapped (bad state → send last good state)
  - Lifespan API instead of deprecated on_event
  - HTTP /health endpoint for frontend pre-check
"""
import asyncio
import json
import math
import os
import sys
import traceback
from contextlib import asynccontextmanager
from typing import Any, Dict, List

import numpy as np

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agents.apex_nav_agent import ApexNavAgent
from agents.apf_agent import APFAgent
from agents.ddpg_agent import DDPGAgent
from agents.iifds_agent import IIFDSAgent
from agents.td3_agent import TD3Agent
from environment.obstacles import GOAL_POSITION, create_default_field, create_random_field, sample_free_start
from environment.uav_env import DT, MAX_STEPS, UAVEnv
from environment.lidar import nearest_beam_indices
from physics.iifds import default_iifds
from visualization.metrics_tracker import MetricsTracker

TOTAL_EPISODES = 20
BASE_INTERVAL_MS = 60
PAUSE_FRAMES = 30


# ══════════════════════════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════════════════════════

def safe_float(v: Any, default: float = 0.0) -> float:
    """Convert to float, returning default on NaN/Inf/error."""
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def safe_list(arr: Any) -> list:
    """Safely convert numpy array to list, fallback to zeros."""
    try:
        result = arr.tolist()
        # Check for NaN/Inf in the list
        if isinstance(result, list):
            return [safe_float(x) for x in result]
        return result
    except Exception:
        return [0.0, 0.0, 0.0]


# ══════════════════════════════════════════════════════════════════
#  UAV Data Container
# ══════════════════════════════════════════════════════════════════

class UAVData:
    def __init__(self, key: str, color: str, agent: Any, env: UAVEnv):
        self.key = key
        self.color = color
        self.agent = agent
        self.env = env
        self.trail: List[List[float]] = [safe_list(env.position())]
        self.finished = False
        self.last_info: Dict[str, Any] = {
            "distance_to_goal": safe_float(np.linalg.norm(env.position() - GOAL_POSITION)),
            "speed": 0.0,
            "obstacles_avoided": 0,
            "success": False,
            "collision": False,
        }


# ══════════════════════════════════════════════════════════════════
#  Simulation State Machine
# ══════════════════════════════════════════════════════════════════

class SimState:
    def __init__(self):
        self.episode = 1
        self.frame_in_episode = 0
        self.pause_frames_left = 0
        self.phase = self.phase_for_episode(self.episode)
        self.episode_reward = 0.0
        self.pending_next = False
        self.per_uav_reward: Dict[str, float] = {}
        self.logged_events: set = set()
        self.event_log: List[str] = []
        self.uavs: Dict[str, UAVData] = {}

        self.metrics = MetricsTracker()
        self.method_status: Dict[str, str] = {}
        self.completed_methods: set = set()

        self.iifds_controller = default_iifds()
        self.apf_agent = APFAgent()

        self.shared_field = create_default_field(seed=42)

        # Control state
        self.paused = False
        self.speed_multiplier = 1
        self.sim_finished = False

        # Cache last good JSON to send if serialization fails
        self._last_good_json: dict = {}
        self._error_count = 0

        self.setup_uavs(self.phase)

    def phase_for_episode(self, ep: int) -> str:
        if ep <= 5:   return "apf"
        if ep <= 8:   return "iifds"
        if ep <= 11:  return "ddpg"
        if ep <= 14:  return "td3"
        if ep <= 17:  return "apex"
        return "compare"

    def active_method_for_phase(self, phase: str) -> str:
        return {"apf": "APF", "iifds": "IIFDS", "ddpg": "DDPG",
                "td3": "TD3", "apex": "APEX-NAV", "compare": "APEX-NAV"}.get(phase, "APEX-NAV")

    def setup_uavs(self, phase: str):
        self.uavs.clear()
        # A new random scenario per setup; all UAVs of an episode share it.
        self._scenario_counter = getattr(self, "_scenario_counter", 0) + 1
        rng = np.random.default_rng(self._scenario_counter)
        self.shared_field = create_random_field(rng)
        base_start = sample_free_start(rng, self.shared_field)

        def add(key, color, agent, offset):
            try:
                env = UAVEnv(obstacle_field=self.shared_field)
                start = base_start + np.array(offset, dtype=np.float64)
                env.reset(start)
                agent.reset()
                self.uavs[key] = UAVData(key, color, agent, env)
            except Exception as e:
                print(f"[WARN] Failed to setup UAV {key}: {e}")

        self.per_uav_reward = {}

        if phase == "apf":
            add("APF", "#fb923c", APFAgent(), [0, 0, 0])
        elif phase == "iifds":
            add("IIFDS", "#a78bfa", IIFDSAgent(), [0, 0, 0])
        elif phase == "ddpg":
            add("DDPG", "#f472b6", DDPGAgent(), [0, 0, 0])
        elif phase == "td3":
            add("TD3", "#22d3ee", TD3Agent(), [0, 0, 0])
        elif phase == "apex":
            add("APEX-NAV", "#84cc16", ApexNavAgent(), [0, 0, 0])
        else:  # compare
            add("APF", "#fb923c", APFAgent(), [0, 0, 0])
            add("TD3", "#22d3ee", TD3Agent(), [0.5, 0, 0])
            add("APEX-NAV", "#84cc16", ApexNavAgent(), [0, 0.5, 0])

        self.update_method_status()

    def update_method_status(self):
        phase_runners = {
            "apf": {"APF"}, "iifds": {"IIFDS"}, "ddpg": {"DDPG"},
            "td3": {"TD3"}, "apex": {"APEX-NAV"},
            "compare": {"APF", "TD3", "APEX-NAV"},
        }
        running = phase_runners.get(self.phase, {self.active_method_for_phase(self.phase)})
        for name in ["APF", "IIFDS", "DDPG", "TD3", "APEX-NAV"]:
            if name in running:
                self.method_status[name] = "RUNNING"
            elif name in self.completed_methods:
                self.method_status[name] = "DONE"
            else:
                self.method_status[name] = "WAITING"

    def log_event(self, message: str, sim_time: float):
        ts = f"t={sim_time:.1f}s " if sim_time > 0 else ""
        self.event_log.append(f"{ts}{message}")
        if len(self.event_log) > 15:
            self.event_log = self.event_log[-15:]

    def handle_command(self, cmd: str, value: Any = None):
        try:
            if cmd == "pause":
                self.paused = True
            elif cmd == "resume":
                self.paused = False
            elif cmd == "speed":
                self.speed_multiplier = max(1, min(4, int(value or 1)))
            elif cmd == "skip":
                for u in self.uavs.values():
                    u.finished = True
            elif cmd == "restart":
                self.__init__()
        except Exception as e:
            print(f"[WARN] Command error: {e}")

    # ── Physics step (crash-proof) ──
    def step(self):
        if self.paused or self.sim_finished:
            return

        try:
            self._step_inner()
        except Exception as e:
            self._error_count += 1
            print(f"[ERROR] Step failed (#{self._error_count}): {e}")
            # If too many errors in a row, force-finish the episode
            if self._error_count > 10:
                print("[ERROR] Too many failures, skipping episode")
                for u in self.uavs.values():
                    u.finished = True
                self._error_count = 0

    def _step_inner(self):
        if self.pending_next:
            if self.pause_frames_left > 0:
                self.pause_frames_left -= 1
                return

            if self.phase != "compare":
                self.completed_methods.add(self.active_method_for_phase(self.phase))

            self.episode += 1
            self.frame_in_episode = 0
            self.episode_reward = 0.0
            self.pending_next = False
            self.logged_events.clear()

            if self.episode > TOTAL_EPISODES:
                self.sim_finished = True
                self.log_event("ALL EPISODES COMPLETE", 0)
                return

            self.phase = self.phase_for_episode(self.episode)
            self.log_event(f"Starting {self.active_method_for_phase(self.phase)} phase", 0)
            self.setup_uavs(self.phase)
            return

        sim_time = self.frame_in_episode * DT

        # Step UAVs — each UAV independently protected
        for key, u in self.uavs.items():
            if u.finished:
                continue
            try:
                obs = u.env.get_observation()
                action = u.agent.act(u.env, obs)

                # Guard against NaN actions
                if not np.all(np.isfinite(action)):
                    action = np.zeros(3)

                _, r, done, info = u.env.step(action)

                self.per_uav_reward[key] = self.per_uav_reward.get(key, 0.0) + r
                if self.phase != "compare":
                    self.episode_reward += r

                p = u.env.position()
                if np.all(np.isfinite(p)):
                    u.trail.append(safe_list(p))
                if len(u.trail) > 200:
                    u.trail = u.trail[-200:]
                u.last_info = info
                if done or u.env.step_count >= MAX_STEPS:
                    u.finished = True
                self._error_count = 0  # reset on success
            except Exception as e:
                print(f"[WARN] UAV {key} step error: {e}")
                u.finished = True  # kill this UAV, don't crash everything

        # Log events (protected)
        try:
            for key, u in self.uavs.items():
                if isinstance(u.agent, APFAgent) and u.agent.local_minimum:
                    if f"loc_min_{key}" not in self.logged_events:
                        self.log_event(f"{key}: Stuck in local minimum!", sim_time)
                        self.logged_events.add(f"loc_min_{key}")
                elif hasattr(u.agent, "status_label"):
                    lbl = u.agent.status_label()
                    if lbl and f"status_{key}_{lbl}" not in self.logged_events:
                        self.log_event(f"{key}: {lbl}", sim_time)
                        self.logged_events.add(f"status_{key}_{lbl}")
        except Exception:
            pass

        self.frame_in_episode += 1

        # Check episode completion
        if not self.uavs:
            self.pending_next = True
            self.pause_frames_left = PAUSE_FRAMES
            return

        if self.phase == "compare":
            is_complete = all(u.finished for u in self.uavs.values())
        else:
            is_complete = next(iter(self.uavs.values())).finished

        if is_complete:
            self._record_episode_results(sim_time)
            self.pending_next = True
            self.pause_frames_left = PAUSE_FRAMES

    def _record_episode_results(self, sim_time: float):
        try:
            if self.phase == "compare":
                for key, u in self.uavs.items():
                    ok = bool(u.last_info.get("success", False))
                    col = bool(u.last_info.get("collision", False))
                    self.metrics.record(key, ok, u.env.path_length,
                                        self.per_uav_reward.get(key, 0.0), u.env.step_count)
                    if ok:
                        self.log_event(f"[OK] {key} reached goal!", sim_time)
                    if col:
                        self.log_event(f"[FAIL] {key} collided!", sim_time)
            else:
                u = next(iter(self.uavs.values()))
                ok = bool(u.last_info.get("success", False))
                col = bool(u.last_info.get("collision", False))
                method_name = self.active_method_for_phase(self.phase)
                self.metrics.record(method_name, ok, u.env.path_length,
                                    self.episode_reward, u.env.step_count)
                if ok:
                    self.log_event(f"[OK] {method_name} reached goal!", sim_time)
                if col:
                    self.log_event(f"[FAIL] {method_name} collided!", sim_time)
        except Exception as e:
            print(f"[WARN] Recording results failed: {e}")

    # ── JSON state (crash-proof) ──
    def get_state_json(self) -> dict:
        try:
            return self._build_state_json()
        except Exception as e:
            print(f"[ERROR] JSON build failed: {e}")
            # Return last good state if we have one
            if self._last_good_json:
                return self._last_good_json
            # Absolute fallback — minimal valid state
            return {
                "episode": self.episode, "totalEpisodes": TOTAL_EPISODES,
                "phase": self.phase, "uavs": {}, "obstacles": [],
                "goal": GOAL_POSITION.tolist(), "lidar": [],
                "primaryPosition": None, "forceVector": None,
                "betaValue": None, "eventLog": self.event_log,
                "tableData": [], "liveStats": {
                    "method": "—", "distance": 0, "speed": 0,
                    "pathLength": 0, "reward": 0, "steps": 0,
                },
                "transition": False, "nextMethod": "",
                "paused": self.paused, "speed": self.speed_multiplier,
                "simFinished": self.sim_finished,
            }

    def _build_state_json(self) -> dict:
        primary = (self.uavs.get("APEX-NAV") or self.uavs.get("TD3") or
                   self.uavs.get("IIFDS") or self.uavs.get("DDPG") or
                   self.uavs.get("APF"))

        # LiDAR
        lidar_endpoints = []
        if primary:
            try:
                dists = primary.env.last_lidar_distances
                ends = primary.env.last_lidar_endpoints
                idx = nearest_beam_indices(dists, 8)
                lidar_endpoints = [safe_list(ends[i]) for i in idx]
            except Exception:
                pass

        # Force vector
        force_vector = None
        if primary and hasattr(primary.agent, "current_force"):
            try:
                fv = primary.agent.current_force(primary.env)
                if np.all(np.isfinite(fv)):
                    force_vector = safe_list(fv)
            except Exception:
                pass

        # Beta
        beta_value = None
        if primary and hasattr(primary.agent, "beta_value"):
            try:
                beta_value = safe_float(primary.agent.beta_value)
            except Exception:
                pass

        # UAVs
        uav_data = {}
        for key, u in self.uavs.items():
            try:
                uav_data[key] = {
                    "position": safe_list(u.env.position()),
                    "trail": u.trail,
                    "color": u.color,
                    "velocity": safe_list(u.env.velocity()),
                    "finished": bool(u.finished),
                    "success": bool(u.last_info.get("success", False)),
                    "collision": bool(u.last_info.get("collision", False)),
                }
            except Exception:
                pass

        # Obstacles
        obstacles = []
        try:
            for o in self.shared_field.all_obstacles:
                obstacles.append({
                    "position": safe_list(o.position_at(self.shared_field.time)),
                    "radius": safe_float(o.radius, 1.0),
                    "is_dynamic": bool(o.is_dynamic),
                    "center0": safe_list(o.center0) if o.is_dynamic else None,
                })
        except Exception:
            pass

        # Table
        table_data = []
        for method in ["APF", "IIFDS", "DDPG", "TD3", "APEX-NAV"]:
            try:
                m = self.metrics.get(method)
                table_data.append({
                    "method": method,
                    "sr": safe_float(m.success_rate),
                    "path": safe_float(m.mean_path),
                    "reward": safe_float(m.mean_reward),
                    "episodes": int(m.episodes),
                    "status": self.method_status.get(method, "WAITING"),
                })
            except Exception:
                table_data.append({
                    "method": method, "sr": 0, "path": 0, "reward": 0,
                    "episodes": 0, "status": "WAITING",
                })

        result = {
            "episode": self.episode,
            "totalEpisodes": TOTAL_EPISODES,
            "phase": self.phase,
            "uavs": uav_data,
            "obstacles": obstacles,
            "goal": GOAL_POSITION.tolist(),
            "lidar": lidar_endpoints,
            "primaryPosition": safe_list(primary.env.position()) if primary else None,
            "forceVector": force_vector,
            "betaValue": beta_value,
            "eventLog": self.event_log,
            "tableData": table_data,
            "liveStats": {
                "method": self.active_method_for_phase(self.phase),
                "distance": safe_float(primary.last_info.get("distance_to_goal", 0)) if primary else 0.0,
                "speed": safe_float(primary.last_info.get("speed", 0)) if primary else 0.0,
                "pathLength": safe_float(primary.env.path_length) if primary else 0.0,
                "reward": safe_float(self.episode_reward),
                "steps": int(primary.env.step_count) if primary else 0,
            },
            "transition": bool(self.pending_next and self.episode < TOTAL_EPISODES),
            "nextMethod": (self.active_method_for_phase(self.phase_for_episode(self.episode + 1))
                           if self.episode < TOTAL_EPISODES else ""),
            "paused": self.paused,
            "speed": self.speed_multiplier,
            "simFinished": self.sim_finished,
        }

        self._last_good_json = result
        return result


# ══════════════════════════════════════════════════════════════════
#  Global sim state
# ══════════════════════════════════════════════════════════════════

sim_state = SimState()


# ══════════════════════════════════════════════════════════════════
#  Background simulation loop (crash-proof)
# ══════════════════════════════════════════════════════════════════

async def simulation_loop():
    while True:
        try:
            for _ in range(sim_state.speed_multiplier):
                sim_state.step()
        except Exception as e:
            print(f"[ERROR] Simulation loop error: {e}")
        await asyncio.sleep(BASE_INTERVAL_MS / 1000.0)


# ══════════════════════════════════════════════════════════════════
#  FastAPI app with lifespan (replaces deprecated on_event)
# ══════════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(simulation_loop())
    print("[OK] Simulation loop started")
    yield
    task.cancel()


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    """Frontend calls this before WebSocket to confirm server is alive."""
    return JSONResponse({"status": "ok", "episode": sim_state.episode})


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    global sim_state
    await websocket.accept()
    print("[WS] Client connected — resetting simulation")
    sim_state = SimState()  # Fresh sim every time a client connects
    try:
        while True:
            # Non-blocking check for commands
            try:
                raw = await asyncio.wait_for(websocket.receive_text(), timeout=0.01)
                data = json.loads(raw)
                sim_state.handle_command(data.get("cmd", ""), data.get("value"))
            except asyncio.TimeoutError:
                pass
            except json.JSONDecodeError:
                pass
            except WebSocketDisconnect:
                raise
            except Exception:
                pass

            # Send state
            try:
                state_json = sim_state.get_state_json()
                await websocket.send_json(state_json)
            except WebSocketDisconnect:
                raise
            except Exception as e:
                print(f"[ERROR] Send failed: {e}")

            await asyncio.sleep(BASE_INTERVAL_MS / 1000.0)
    except WebSocketDisconnect:
        print("[WS] Client disconnected")
    except Exception as e:
        print(f"[WS] Unexpected error: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
