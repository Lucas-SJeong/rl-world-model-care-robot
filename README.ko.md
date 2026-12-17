# 모비 (Mobi) — 감정을 가진 돌봄 로봇

> **Language:** [English](./README.md) | **한국어**

**모비**(Mobi)는 혼자 계신 어르신 곁에서 감정을 표현하며 지내다가, 이상한 낌새가 있으면 직접 찾아가 확인하는 돌봄 로봇입니다.

- 설계·결정 원본: [Notion](https://app.notion.com/p/40988052fe5d817ea261e7fe704e80b5)
- 저장소 구조와 모듈 간 약속: [docs/architecture.md](docs/architecture.md)
- 월드모델 · 강화학습 패키지 (`feat/care_rl-world-model` 브랜치): [rl_training/README.md](https://github.com/Lucas-SJeong/rl-world-model-care-robot/blob/feat/care_rl-world-model/rl_training/README.md)
- AI 실행 안내와 모델 현황: [AI/README.md](AI/README.md)
- 젬마 학습·평가 현황: [AI/reports/gemma-status.md](AI/reports/gemma-status.md)

## 폴더

| 폴더 | 내용 |
|---|---|
| `docs/` | 설계 문서 |
| `rl_training/` (`feat/care_rl-world-model`) | STORM v2 × TD-MPC2 계층 월드모델(60D Gemma VLM v2), V-trace/Safe-MPPI 강화학습, 6-DOF 표현 정책, SafetyShield, 시뮬레이션, ONNX 배포 |
| `AI/` | AI 실행 코드, 서버 실행 파일, 모델·실험 현황 |
| `ros2_ws/src/` | ROS 2 패키지 (Orin에서 실행) |
| `firmware/` | MCU 펌웨어 (ESP32-S3 화면, Nucleo 바디) |
| `cad/` | 3D 출력 부품 설계와 출력 안내 |
| `models/` | AI 모델 (git 미포함) |

## 개발 환경

- Ubuntu 24.04, ROS 2 Jazzy (Orin: JetPack 7.2.1)
- 빌드: `cd ros2_ws && colcon build`
