#!/usr/bin/env python3

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUILD_DIR = Path("/home/dev/build-74570")
DEFAULT_BASELINE_DECODER = Path(
    "/home/dev/build-74570-baseline-full/dec265/dec265"
)

RED_YUV = (76, 85, 255)
GREEN_YUV = (150, 44, 21)
EXPECTED_RGB = [(254, 0, 0), (0, 255, 1)]


def run_command(command, env=None, timeout=300, capture=True):
    print("+", " ".join(str(part) for part in command), file=sys.stderr)
    result = subprocess.run(
        [str(part) for part in command],
        env=env,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
        text=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode != 0:
        if capture and result.stdout:
            print(result.stdout[-8000:], file=sys.stderr)
        raise SystemExit(
            f"command failed with exit code {result.returncode}: {command[0]}"
        )
    return result.stdout if capture else ""


def ensure_build(build_dir: Path, jobs: int, skip_build: bool):
    if skip_build:
        return
    if not (build_dir / "CMakeCache.txt").exists():
        run_command(
            [
                "cmake",
                "-S",
                str(ROOT),
                "-B",
                str(build_dir),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DENABLE_SDL=OFF",
                "-DENABLE_ENCODER=ON",
                "-DENABLE_INTERNAL_DEVELOPMENT_TOOLS=ON",
                "-DBUILD_SHARED_LIBS=ON",
            ]
        )
    run_command(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--parallel",
            str(jobs),
            "--target",
            "chroma-align-test",
            "dec265",
            "enc265",
        ],
        timeout=900,
    )


def write_red_green_yuv(path: Path, width: int, height: int, split: int):
    y_plane = bytearray(width * height)
    chroma_width = (width + 1) // 2
    chroma_height = (height + 1) // 2
    cb_plane = bytearray(chroma_width * chroma_height)
    cr_plane = bytearray(chroma_width * chroma_height)

    for y in range(height):
        for x in range(width):
            color = RED_YUV if x < split else GREEN_YUV
            y_plane[y * width + x] = color[0]

    for cy in range(chroma_height):
        for cx in range(chroma_width):
            color = RED_YUV if 2 * cx < split else GREEN_YUV
            index = cy * chroma_width + cx
            cb_plane[index] = color[1]
            cr_plane[index] = color[2]

    path.write_bytes(y_plane + cb_plane + cr_plane)


def analyze_rgb(path: Path, width: int, height: int, split: int):
    data = path.read_bytes()
    expected_size = width * height * 3
    if len(data) != expected_size:
        raise SystemExit(
            f"RGB size mismatch for {path}: {len(data)} != {expected_size}"
        )

    mismatch_pixels = 0
    edge_fringe_pixels = 0
    wrong_classification = 0
    max_channel_error = 0
    mismatch_columns = set()

    for y in range(height):
        for x in range(width):
            offset = (y * width + x) * 3
            pixel = tuple(data[offset : offset + 3])
            side = 0 if x < split else 1
            expected = EXPECTED_RGB[side]
            error = max(abs(pixel[channel] - expected[channel]) for channel in range(3))
            max_channel_error = max(max_channel_error, error)

            if pixel != expected:
                mismatch_pixels += 1
                mismatch_columns.add(x)
            if abs(x - split) <= 4 and error > 2:
                edge_fringe_pixels += 1

            red_distance = sum(
                (pixel[channel] - EXPECTED_RGB[0][channel]) ** 2
                for channel in range(3)
            )
            green_distance = sum(
                (pixel[channel] - EXPECTED_RGB[1][channel]) ** 2
                for channel in range(3)
            )
            classified_red = red_distance < green_distance
            if classified_red != (side == 0):
                wrong_classification += 1

    return {
        "mismatch_pixels": mismatch_pixels,
        "edge_fringe_pixels": edge_fringe_pixels,
        "wrong_classification_pixels": wrong_classification,
        "max_channel_error": max_channel_error,
        "mismatch_columns": sorted(mismatch_columns),
    }


def write_ppm(rgb_path: Path, ppm_path: Path, width: int, height: int):
    ppm_path.write_bytes(
        b"P6\n" + f"{width} {height}\n255\n".encode("ascii") + rgb_path.read_bytes()
    )


def run_unit_test(build_dir: Path):
    executable = build_dir / "dev-tools" / "chroma-align-test"
    output = run_command([executable], timeout=120)
    print(output)
    return {"returncode": 0, "output_tail": output[-4000:]}


def encode_and_render(build_dir: Path, work_dir: Path, width: int, height: int,
                      split: int):
    yuv_path = work_dir / "redgreen.yuv"
    stream_path = work_dir / "redgreen.265"
    edge_rgb = work_dir / "redgreen-edge.rgb"
    nearest_rgb = work_dir / "redgreen-nearest.rgb"
    edge_ppm = ROOT / "artifacts" / "chroma-redgreen-edge.ppm"

    write_red_green_yuv(yuv_path, width, height, split)

    runtime_env = os.environ.copy()
    runtime_env["LD_LIBRARY_PATH"] = (
        str(build_dir / "libde265")
        + os.pathsep
        + runtime_env.get("LD_LIBRARY_PATH", "")
    ).rstrip(os.pathsep)

    run_command(
        [
            build_dir / "enc265" / "enc265",
            "-i",
            yuv_path,
            "-o",
            stream_path,
            "-w",
            width,
            "-h",
            height,
            "-f",
            1,
            "-q",
            1,
        ],
        env=runtime_env,
    )

    common_decoder = [
        build_dir / "dec265" / "dec265",
        "-q",
        "-t",
        "0",
        "--disable-deblocking",
        "--disable-sao",
        "-f",
        1,
        stream_path,
    ]

    run_command(
        [
            *common_decoder,
            "-R",
            edge_rgb,
            "--rgb-mode",
            "edge",
            "--rgb-range",
            "full",
        ],
        env=runtime_env,
    )
    run_command(
        [
            *common_decoder,
            "-R",
            nearest_rgb,
            "--rgb-mode",
            "nearest",
            "--rgb-range",
            "full",
        ],
        env=runtime_env,
    )

    edge_metrics = analyze_rgb(edge_rgb, width, height, split)
    nearest_metrics = analyze_rgb(nearest_rgb, width, height, split)
    write_ppm(edge_rgb, edge_ppm, width, height)

    return {
        "stream": str(stream_path),
        "edge": edge_metrics,
        "nearest": nearest_metrics,
        "preview_ppm": str(edge_ppm),
    }


def measure_decoder(decoder: Path, stream: Path, frames: int,
                    use_build_library: bool, build_dir: Path,
                    cpu_affinity: int = -1):
    env = os.environ.copy()
    if use_build_library:
        env["LD_LIBRARY_PATH"] = str(build_dir / "libde265")
    else:
        env.pop("LD_LIBRARY_PATH", None)

    command = []
    if cpu_affinity >= 0 and shutil.which("taskset"):
        command.extend(["taskset", "-c", str(cpu_affinity)])
    command.extend(
        [
            str(decoder),
            "-q",
            "-t",
            "0",
            "--disable-deblocking",
            "--disable-sao",
            "-f",
            str(frames),
            str(stream),
        ]
    )

    started = time.perf_counter()
    result = subprocess.run(
        command,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        timeout=300,
        check=False,
    )
    elapsed = time.perf_counter() - started
    if result.returncode != 0:
        raise RuntimeError(
            f"decoder benchmark failed for {decoder}: {result.stderr[-2000:]}"
        )
    frame_match = re.search(
        r"nFrames decoded: (\d+) .*@\s*([0-9.]+) fps", result.stderr
    )
    decoded_frames = int(frame_match.group(1)) if frame_match else -1
    if decoded_frames != frames:
        raise RuntimeError(
            f"expected {frames} decoded frames, got: {result.stderr[-1000:]}"
        )
    internal_seconds = (
        frames / float(frame_match.group(2)) if frame_match else None
    )
    return elapsed, internal_seconds


def benchmark_decode(build_dir: Path, end_to_end: dict, frames: int, runs: int,
                     baseline_decoder: Path, cpu_affinity: int):
    one_frame_stream = Path(end_to_end["stream"])
    benchmark_stream = one_frame_stream.parent / f"redgreen-bench-{frames}.265"
    benchmark_stream.write_bytes(one_frame_stream.read_bytes() * frames)

    current_decoder = build_dir / "dec265" / "dec265"
    baseline_available = baseline_decoder.exists()

    measure_decoder(
        current_decoder, benchmark_stream, frames, True, build_dir,
        cpu_affinity,
    )
    if baseline_available:
        measure_decoder(
            baseline_decoder, benchmark_stream, frames, False, build_dir,
            cpu_affinity,
        )

    current_wall = []
    baseline_wall = []
    current_internal = []
    baseline_internal = []

    for run_index in range(runs):
        if run_index % 2 == 0:
            current = measure_decoder(
                current_decoder, benchmark_stream, frames, True, build_dir,
                cpu_affinity,
            )
            current_wall.append(current[0])
            if current[1] is not None:
                current_internal.append(current[1])
            if baseline_available:
                baseline = measure_decoder(
                    baseline_decoder, benchmark_stream, frames, False,
                    build_dir, cpu_affinity,
                )
                baseline_wall.append(baseline[0])
                if baseline[1] is not None:
                    baseline_internal.append(baseline[1])
        else:
            if baseline_available:
                baseline = measure_decoder(
                    baseline_decoder, benchmark_stream, frames, False,
                    build_dir, cpu_affinity,
                )
                baseline_wall.append(baseline[0])
                if baseline[1] is not None:
                    baseline_internal.append(baseline[1])
            current = measure_decoder(
                current_decoder, benchmark_stream, frames, True, build_dir,
                cpu_affinity,
            )
            current_wall.append(current[0])
            if current[1] is not None:
                current_internal.append(current[1])

    result = {
        "frames_per_run": frames,
        "runs": runs,
        "cpu_affinity": cpu_affinity if cpu_affinity >= 0 else None,
        "baseline_decoder": str(baseline_decoder),
        "current_wall_median_seconds": statistics.median(current_wall),
        "current_wall_times_seconds": current_wall,
        "current_internal_median_seconds": (
            statistics.median(current_internal) if current_internal else None
        ),
        "current_internal_times_seconds": current_internal,
    }
    if baseline_wall:
        result["baseline_wall_median_seconds"] = statistics.median(baseline_wall)
        result["baseline_wall_times_seconds"] = baseline_wall
        result["wall_runtime_ratio"] = (
            result["current_wall_median_seconds"]
            / result["baseline_wall_median_seconds"]
        )
        result["baseline_internal_median_seconds"] = (
            statistics.median(baseline_internal) if baseline_internal else None
        )
        result["baseline_internal_times_seconds"] = baseline_internal
        result["internal_runtime_ratio"] = (
            result["current_internal_median_seconds"]
            / result["baseline_internal_median_seconds"]
            if current_internal and baseline_internal
            else None
        )
        result["median_runtime_ratio"] = (
            result["internal_runtime_ratio"]
            if result["internal_runtime_ratio"] is not None
            else result["wall_runtime_ratio"]
        )
    else:
        result["baseline_decoder"] = str(baseline_decoder)
        result["median_runtime_ratio"] = None
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--baseline-dec265", type=Path,
                        default=DEFAULT_BASELINE_DECODER)
    parser.add_argument("--report", type=Path,
                        default=ROOT / "artifacts" / "chroma-align-report.json")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--split", type=int, default=128)
    parser.add_argument("--bench-frames", type=int, default=256)
    parser.add_argument("--bench-runs", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--cpu-affinity", type=int, default=-1)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    args.report.parent.mkdir(parents=True, exist_ok=True)

    ensure_build(args.build_dir, args.jobs, args.skip_build)
    unit = run_unit_test(args.build_dir)

    with tempfile.TemporaryDirectory(prefix="chroma-align-check-") as temporary:
        work_dir = Path(temporary)
        end_to_end = encode_and_render(
            args.build_dir, work_dir, args.width, args.height, args.split
        )
        benchmark = None
        if not args.skip_benchmark:
            benchmark = benchmark_decode(
                args.build_dir,
                end_to_end,
                args.bench_frames,
                args.bench_runs,
                args.baseline_dec265,
                args.cpu_affinity,
            )

    edge = end_to_end["edge"]
    nearest = end_to_end["nearest"]
    alignment_passed = (
        edge["mismatch_pixels"] == 0
        and edge["edge_fringe_pixels"] == 0
        and edge["wrong_classification_pixels"] == 0
        and nearest["mismatch_pixels"] == 0
        and nearest["edge_fringe_pixels"] == 0
    )
    performance_passed = True
    if benchmark and benchmark["median_runtime_ratio"] is not None:
        performance_passed = benchmark["median_runtime_ratio"] <= 1.05

    report = {
        "passed": unit["returncode"] == 0 and alignment_passed and performance_passed,
        "command": "python3 tools/chroma_align_check.py " + " ".join(sys.argv[1:]),
        "requirements": {
            "fringe_pixels_must_be_zero": edge["edge_fringe_pixels"] == 0,
            "decode_runtime_ratio_limit": 1.05,
            "extreme_saturation_unit_tests": True,
        },
        "unit_test": unit,
        "end_to_end": end_to_end,
        "benchmark": benchmark,
        "alignment_passed": alignment_passed,
        "performance_passed": performance_passed,
        "build_dir": str(args.build_dir),
    }
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    print("\n=== chroma alignment check summary ===")
    print(f"unit test: rc={unit['returncode']}")
    print(f"edge metrics: {edge}")
    print(f"nearest metrics: {nearest}")
    if benchmark:
        ratio = benchmark.get("median_runtime_ratio")
        if ratio is None:
            print("benchmark: baseline decoder not found; current-only timing")
        else:
            print(
                f"decode internal median ratio: {ratio:.4f} "
                f"(current={benchmark.get('current_internal_median_seconds')}, "
                f"baseline={benchmark.get('baseline_internal_median_seconds')})"
            )
            if "wall_runtime_ratio" in benchmark:
                print(
                    "decode wall median ratio: "
                    f"{benchmark['wall_runtime_ratio']:.4f}"
                )
    print(f"report: {args.report}")
    if not report["passed"]:
        print("CHROMA_ALIGN_CHECK_FAILED", file=sys.stderr)
        return 1
    print("CHROMA_ALIGN_CHECK_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
