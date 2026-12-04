#!/usr/bin/env python3
"""Live TurtleBot3 Front/Gaze Camera Viewer Window with Korean HUD Overlay.

Subscribes to:
  - /camera/image_raw (sensor_msgs/msg/Image): Live robot gaze camera view
  - /storm_status (std_msgs/msg/String): JSON telemetry (relationship, caution,
    confidence, gaze yaw, trembling, eye-covering, patrol mode)
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
import os
import signal
import sys
import time
from typing import Any

import numpy as np
from PIL import Image as PilImage
from PIL import ImageDraw, ImageFont, ImageTk
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image as RosImage
from std_msgs.msg import String as RosString

STYLE_KO: dict[str, tuple[str, tuple[int, int, int]]] = {
    "urgent": ("긴급 출동!", (235, 45, 45)),
    "cowering": ("눈 가림 / 웅크림", (175, 65, 225)),
    "startled_flee": ("놀람 도주", (240, 120, 30)),
    "hesitant": ("경계 / 머뭇거림", (235, 185, 35)),
    "cautious": ("신중 탐색", (220, 200, 75)),
    "calm": ("평온", (55, 185, 120)),
    "eager": ("활기 / 확신", (40, 215, 110)),
}

PATROL_KO: dict[str, str] = {
    "family_vicinity": "주인 근방 배회",
    "wm_follow": "WM 예측 추적",
    "epsilon_explore": "자유 탐험",
    "search_unknown": "주인 수색",
}

GESTURE_KO: dict[str, str] = {
    "none": "대기",
    "nod": "끄덕임",
    "shake": "도리도리",
    "wave": "손흔듦",
    "flap": "날갯짓",
    "droop": "축처짐",
    "flinch": "움찔",
    "cover_eyes": "팔가림",
    "tremble": "떨림",
}

GAZE_KO: dict[str, str] = {
    "owner_focus": "주인주시",
    "curious_glance": "주변둘러보기",
    "face_check": "얼굴확인",
    "face_lock": "얼굴응시",
    "body_lock": "신체응시",
    "fall_lock": "낙상고정",
    "wm_track": "WM추적",
    "explore_scan": "탐색스캔",
}

PHASE_KO: dict[str, str] = {
    "companion": "주인동행",
    "explore": "자유탐험",
    "return_to_owner": "주인복귀",
    "owner_call_seek": "주인호출탐색",
    "owner_call_interact": "주인대화중",
}

REGIME_KO: dict[str, str] = {
    "calm": "평온",
    "head_tilt": "갸우뚱",
    "dizzy": "어지러움",
    "sulky": "삐짐",
    "gloom_sad": "침울/슬픔",
    "surprise": "놀람",
    "joy": "기쁨",
    "fear": "공포",
    "happiness": "행복",
    # Backward-compatible aliases
    "joy_affection": "기쁨",
    "curious_playful": "갸우뚱",
    "comfort_empathy": "침울/슬픔",
    "wary_cautious": "경계",
    "startled_fear": "놀람",
    "panic_cower": "공포",
}

STANCE_KO: dict[str, str] = {
    "affirm": "긍정(끄덕)",
    "refuse": "부정(도리도리)",
}


def _font_supports_hangul(font: ImageFont.FreeTypeFont) -> bool:
    """Verify the font actually renders Hangul glyphs instead of .notdef tofu boxes."""
    try:
        m_notdef = np.array(font.getmask("\uffff"))
        m_ga = np.array(font.getmask("가"))
        m_nak = np.array(font.getmask("낙"))
        if m_ga.size == 0 or m_nak.size == 0:
            return False
        if m_ga.shape == m_notdef.shape and np.array_equal(m_ga, m_notdef):
            return False
        if m_nak.shape == m_notdef.shape and np.array_equal(m_nak, m_notdef):
            return False
        if m_ga.shape == m_nak.shape and np.array_equal(m_ga, m_nak):
            return False
        return True
    except Exception:
        return False


@lru_cache(maxsize=16)
def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        "/mnt/c/Windows/Fonts/malgunbd.ttf",
        "/mnt/c/Windows/Fonts/malgun.ttf",
        "/mnt/c/Windows/Fonts/gulim.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/usr/share/fonts/truetype/unfonts-core/UnDotumBold.ttf",
        "/usr/share/fonts/truetype/unfonts-core/UnDotum.ttf",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    fallback: ImageFont.FreeTypeFont | None = None
    for path in candidates:
        if os.path.isfile(path):
            try:
                f = ImageFont.truetype(path, size=size)
                if _font_supports_hangul(f):
                    return f
                if fallback is None:
                    fallback = f
            except Exception:
                continue
    return fallback if fallback is not None else ImageFont.load_default()


def render_hud_frame(
    rgb_frame: np.ndarray | None,
    status: dict[str, Any],
    width: int = 760,
    height: int = 440,
    now_sec: float = 0.0,
) -> PilImage.Image:
    """Compose the live camera frame + Korean HUD overlay (also usable in headless unit tests)."""
    if rgb_frame is not None and rgb_frame.ndim == 3 and rgb_frame.shape[2] >= 3:
        base = PilImage.fromarray(rgb_frame[:, :, :3].astype(np.uint8), mode="RGB").resize(
            (width, height), PilImage.Resampling.BILINEAR
        )
    else:
        base = PilImage.new("RGB", (width, height), color=(24, 28, 36))

    # Subtle visual camera shake when Mobi is trembling
    tremble = float(status.get("tremble_intensity", 0.0) or 0.0)
    if tremble >= 0.20 and rgb_frame is not None:
        dx = int(round(6.0 * tremble * math.sin(now_sec * 32.0)))
        dy = int(round(4.0 * tremble * math.cos(now_sec * 27.0)))
        shifted = PilImage.new("RGB", (width, height), color=(18, 20, 26))
        shifted.paste(base, (dx, dy))
        base = shifted

    rgba = base.convert("RGBA")
    overlay = PilImage.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    f_lg = _load_font(18)
    f_md = _load_font(14)
    f_sm = _load_font(12)

    if rgb_frame is None:
        draw.text(
            (width // 2 - 155, height // 2 - 14),
            "카메라 영상 수신 대기 중 (/camera/image_raw)...",
            fill=(210, 220, 235, 255),
            font=f_md,
        )

    # Top dark HUD strip
    draw.rectangle([(0, 0), (width, 54)], fill=(12, 16, 24, 188))

    style = str(status.get("motion_style", status.get("storm_motion_style", "calm")))
    style_txt, style_rgb = STYLE_KO.get(style, (style, (90, 175, 220)))
    draw.rounded_rectangle([(10, 9), (185, 44)], radius=8, fill=(*style_rgb, 235))
    draw.text((22, 16), style_txt, fill=(255, 255, 255, 255), font=f_lg)

    # Person relationship & identity verification badge in HUD (strictly vision-perceived count!)
    is_stranger = bool(status.get("is_stranger", False))
    n_people = int(status.get("perceived_num_people", status.get("num_people", 0)) or 0)
    id_src = str(status.get("identity_source", "none"))
    id_tag = {
        "face_verified": "얼굴확인",
        "appearance_inferred": "외형추정",
        "wm_inferred": "WM추정",
        "unverified": "미확인!",
    }.get(id_src, "탐색중")
    intimacy = float(status.get("intimacy", 0.78) or 0.78)
    id_mismatch = bool(status.get("identity_mismatch", False))
    if id_mismatch:
        rel_txt = f"! 착각정정! 낯선인물 ({n_people}명, 친밀 {intimacy:.2f})"
        rel_col = (235, 65, 35, 240)
    elif n_people == 0:
        rel_txt = "○ 인지 인원 0명 (시야 탐색 중)"
        rel_col = (52, 68, 92, 225)
    elif id_src == "unverified":
        rel_txt = f"? 미확인 {n_people}명 [얼굴확인중] (경계유지)"
        rel_col = (210, 120, 20, 235)
    elif is_stranger:
        rel_txt = f"◆ 낯선 외부인 {n_people}명 [{id_tag}] (친밀 {intimacy:.2f})"
        rel_col = (225, 48, 48, 230)
    elif intimacy < 0.45:
        rel_txt = f"◆ 방문자 {n_people}명 [{id_tag}] (친밀 {intimacy:.2f})"
        rel_col = (230, 135, 25, 230)
    else:
        rel_txt = f"● 가족 {n_people}명 [{id_tag}] (친밀 {intimacy:.2f})"
        rel_col = (28, 175, 82, 230)
    draw.rounded_rectangle([(198, 10), (485, 43)], radius=8, fill=rel_col)
    draw.text((208, 17), rel_txt, fill=(255, 255, 255, 255), font=f_md)

    # Top-right 6-DOF CAD status: Neck (Y: +/-90 deg, P: -35..+30 deg) + Penguin Arm gesture
    neck_deg = float(status.get("neck_yaw_deg", 0.0) or 0.0)
    pitch_deg = float(status.get("neck_pitch_deg", 0.0) or 0.0)
    gest_ko = GESTURE_KO.get(str(status.get("robot_gesture", "none")), "대기")
    dom_reg = str(status.get("organic_dominant") or status.get("emotion_regime") or "")
    sec_reg = str(status.get("organic_secondary", "none") or "none")
    expr_reg = REGIME_KO.get(dom_reg, "")
    sec_ko = REGIME_KO.get(sec_reg, "") if sec_reg not in ("none", dom_reg) else ""
    expr_sty = int(status.get("expression_style_id", 0) or 0)
    stance_ko = STANCE_KO.get(str(status.get("command_stance", "none")), "")
    if stance_ko:
        arm_lbl = f"{stance_ko}#{expr_sty}"
    elif expr_reg and sec_ko:
        arm_lbl = f"{expr_reg}+{sec_ko}#{expr_sty}"
    elif expr_reg:
        arm_lbl = f"{expr_reg}#{expr_sty}"
    else:
        arm_lbl = gest_ko
    draw.rounded_rectangle([(492, 10), (width - 10, 43)], radius=8, fill=(28, 36, 52, 220))
    draw.text((500, 17), f"목 Y:{neck_deg:+4.0f}° P:{pitch_deg:+3.0f}° | {arm_lbl}", fill=(115, 235, 255, 255), font=f_md)
    # Mini yaw gauge bar (+/- 90 deg pan servo range)
    gx0, gx1, gy = 700, width - 16, 27
    gmid = (gx0 + gx1) // 2
    draw.line([(gx0, gy), (gx1, gy)], fill=(120, 140, 165, 220), width=3)
    draw.line([(gmid, gy - 6), (gmid, gy + 6)], fill=(200, 215, 230, 220), width=2)
    marker_x = int(np.clip(gmid - (neck_deg / 90.0) * ((gx1 - gx0) // 2), gx0, gx1))
    draw.ellipse([(marker_x - 4, gy - 4), (marker_x + 4, gy + 4)], fill=(45, 235, 255, 255))

    # Center alerts: Camera-Confirmed Fall Emergency, Sound/WM Investigation, Cover Eyes, or Trembling
    cover_eyes = bool(status.get("cover_eyes", False)) or status.get("robot_gesture") == "cover_eyes"
    belief_src = str(status.get("belief_source", "none"))
    if status.get("fall_confirmed"):
        fall_lbl = (
            "낙상 현장 확인 완료! (카메라 지속 주시)"
            if status.get("fall_verified")
            else "비상! 낙상 카메라 인식 -> 지속 주시 접근"
        )
        draw.rounded_rectangle([(width // 2 - 210, 64), (width // 2 + 210, 98)], radius=10, fill=(220, 30, 30, 225))
        draw.text((width // 2 - 190, 71), fall_lbl, fill=(255, 255, 255, 255), font=f_lg)
    elif id_mismatch:
        draw.rounded_rectangle([(width // 2 - 210, 64), (width // 2 + 210, 98)], radius=10, fill=(230, 85, 25, 235))
        draw.text((width // 2 - 190, 71), "외형 착각 감지! 얼굴 불일치 → 반응 정정", fill=(255, 255, 255, 255), font=f_lg)
    elif status.get("name_call_active") and not cover_eyes:
        draw.rounded_rectangle([(width // 2 - 195, 64), (width // 2 + 195, 98)], radius=10, fill=(35, 155, 215, 230))
        draw.text((width // 2 - 175, 71), "'모비야' 호출 감지 — DOA 위치 탐색·응답", fill=(255, 255, 255, 255), font=f_lg)
    elif ("sound" in belief_src) and not status.get("person_visible") and not cover_eyes:
        draw.rounded_rectangle([(width // 2 - 195, 64), (width // 2 + 195, 98)], radius=10, fill=(220, 145, 20, 225))
        draw.text((width // 2 - 172, 71), "소리/WM 감지 — 카메라 확인 이동 중", fill=(255, 255, 255, 255), font=f_lg)
    elif cover_eyes:
        draw.rounded_rectangle([(width // 2 - 180, 64), (width // 2 + 180, 102)], radius=10, fill=(135, 45, 200, 220))
        draw.text((width // 2 - 148, 73), "펭귄팔로 몸·얼굴 감싸는 중 (웅크림)", fill=(255, 255, 255, 255), font=f_lg)
    elif status.get("showcase_caption"):
        cap = str(status["showcase_caption"])
        draw.rounded_rectangle([(12, 62), (width - 12, 96)], radius=10, fill=(24, 92, 168, 225))
        draw.text((24, 70), cap, fill=(255, 255, 255, 255), font=f_md)

    inter_list = status.get("organic_intersections") or []
    if isinstance(inter_list, list) and len(inter_list) > 0:
        chips = " · ".join(f"{REGIME_KO.get(str(k), str(k))} {float(v):.2f}" for k, v in inter_list[:3])
        draw.rounded_rectangle([(12, height - 92), (width - 12, height - 66)], radius=7, fill=(18, 24, 38, 210))
        draw.text((22, height - 86), f"감정 교집합: [{chips}]", fill=(165, 240, 205, 255), font=f_sm)

    if tremble >= 0.20:
        wave = "~~~" if int(now_sec * 8) % 2 == 0 else "≈≈≈"
        draw.rounded_rectangle([(12, 64), (245, 96)], radius=8, fill=(225, 130, 20, 225))
        draw.text((22, 71), f"{wave} 떨고 있음 ({int(tremble * 100)}%) {wave}", fill=(255, 255, 255, 255), font=f_md)

    # Bottom telemetry & 3D badge legend bar
    draw.rectangle([(0, height - 62), (width, height)], fill=(12, 16, 24, 196))
    caut = float(status.get("caution", 0.0) or 0.0)
    conf = float(status.get("activity_confidence", status.get("storm_activity_confidence", 0.7)) or 0.7)
    fam = float(status.get("env_familiarity", status.get("storm_env_familiarity", 0.5)) or 0.5)
    buf = float(status.get("social_buffer", 0.0) or 0.0)
    eps = float(status.get("explore_epsilon", 0.15) or 0.15)
    if status.get("fall_confirmed"):
        phase_str = "[낙상비상] "
        pmode = "카메라 지속 주시" if status.get("person_visible") else "시야 재포착"
    else:
        pmode = PATROL_KO.get(str(status.get("patrol_mode", "")), str(status.get("patrol_mode", "탐색")))
        phase = PHASE_KO.get(str(status.get("activity_phase", "")), str(status.get("activity_phase", "")))
        phase_str = f"[{phase}] " if phase else ""
    dist_m = float(status.get("elder_dist_m", 0.0) or 0.0)
    lidar_m = float(status.get("min_lidar_dist_m", 0.0) or 0.0)
    vis = "시야감지" if status.get("person_visible") else f"가림({belief_src})"
    gaze_ko = GAZE_KO.get(str(status.get("gaze_behavior", "")), "")
    gaze_tag = f" | 시선:{gaze_ko}" if gaze_ko else ""

    line1 = (
        f"경계 {caut:.2f} | 확신 {conf:.2f} | 친숙 {fam:.2f} | "
        f"{phase_str}{pmode}(ε={eps:.2f}){gaze_tag} | {vis} {dist_m:.2f}m | LiDAR {lidar_m:.2f}m"
    )
    draw.text((12, height - 54), line1, fill=(235, 242, 252, 255), font=f_md)
    legend = "Mobi 6-DOF(D435 z=436mm) | [초록 원]=가족  [빨강 마름모]=낯선 외부인  [주황 마름모]=방문자  [하늘]=D435 시선"
    draw.text((12, height - 26), legend, fill=(175, 205, 230, 245), font=f_sm)

    return PilImage.alpha_composite(rgba, overlay).convert("RGB")


class FrontCameraViewerNode(Node):
    def __init__(self, image_topic: str = "/camera/image_raw", status_topic: str = "/storm_status") -> None:
        super().__init__("mobi_front_camera_viewer")
        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )
        self.latest_rgb: np.ndarray | None = None
        self.latest_status: dict[str, Any] = {}
        self.create_subscription(RosImage, image_topic, self._on_image, qos_sensor)
        self.create_subscription(RosString, status_topic, self._on_status, 10)

    def _on_image(self, msg: RosImage) -> None:
        h, w = int(msg.height), int(msg.width)
        if h <= 0 or w <= 0:
            return
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        enc = msg.encoding.lower()
        if enc in ("rgb8", "bgr8") and buf.size >= h * w * 3:
            img = buf[: h * w * 3].reshape((h, w, 3))
            self.latest_rgb = img[:, :, ::-1].copy() if enc == "bgr8" else img.copy()
        elif enc in ("rgba8", "bgra8") and buf.size >= h * w * 4:
            img = buf[: h * w * 4].reshape((h, w, 4))[:, :, :3]
            self.latest_rgb = img[:, :, ::-1].copy() if enc == "bgra8" else img.copy()

    def _on_status(self, msg: RosString) -> None:
        try:
            data = json.loads(msg.data)
            if isinstance(data, dict):
                self.latest_status = data
        except Exception:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="TurtleBot3 Waffle Live Front Camera Viewer with HUD")
    parser.add_argument("--image-topic", default="/camera/image_raw")
    parser.add_argument("--status-topic", default="/storm_status")
    parser.add_argument("--width", type=int, default=760)
    parser.add_argument("--height", type=int, default=440)
    args, _ = parser.parse_known_args()

    import tkinter as tk

    rclpy.init()
    node = FrontCameraViewerNode(image_topic=args.image_topic, status_topic=args.status_topic)

    root = tk.Tk()
    root.title("TurtleBot3 / Mobi 정면 카메라 시점 (실시간 HUD)")
    root.configure(bg="#10141c")
    root.resizable(False, False)

    label = tk.Label(root, bg="#10141c", bd=0)
    label.pack()

    running = [True]

    def _stop(*_a: Any) -> None:
        running[0] = False
        try:
            root.quit()
        except Exception:
            pass

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    root.protocol("WM_DELETE_WINDOW", _stop)

    photo_ref: list[Any] = [None]

    def _tick() -> None:
        if not running[0] or not rclpy.ok():
            try:
                root.destroy()
            except Exception:
                pass
            return
        for _ in range(4):
            rclpy.spin_once(node, timeout_sec=0.002)
        frame = render_hud_frame(
            node.latest_rgb,
            node.latest_status,
            width=args.width,
            height=args.height,
            now_sec=time.monotonic(),
        )
        photo = ImageTk.PhotoImage(frame)
        photo_ref[0] = photo
        label.configure(image=photo)
        root.after(40, _tick)

    root.after(50, _tick)
    try:
        root.mainloop()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
