"""TensorBoard `events.out.tfevents.*`에서 스칼라 곡선을 읽는다 (분석 전용).

까닭 `[확실]`: `.venv`에 `tensorboard`·`tensorflow`·`tbparse`가 없고, 학습 로그는
RSL-RL이 남긴 tfevents 파일 하나뿐이다. 그 파일에서 `Episode_Reward/*` 같은
스칼라를 읽어야 **학습 도중의 보상 항 값**을 사후에 확인할 수 있다 (D414 §1).
시뮬레이터도 GPU도 쓰지 않는다 - 파일을 바이트로 읽는다.

무엇을 읽는가 `[확실]`: TFRecord 틀(길이 8바이트 · crc 4 · 본문 · crc 4) 안의
`Event` protobuf에서 **field 2 = step**(varint)과 **field 5 = Summary**만 본다.
`Summary.value[]`의 **field 1 = tag**(문자열)와 **field 2 = simple_value**(float32)
짝만 꺼내고, 히스토그램·이미지·텐서는 건너뛴다. crc는 **검사하지 않는다** -
파일이 깨졌으면 protobuf 해독이 먼저 실패한다.

쓰는 법:

    env -u PYTHONPATH .venv/bin/python scripts/tb_scalars.py <events 파일> [태그조각 ...]
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

#: `[확실]` TFRecord 머리: 길이(uint64) + crc(uint32). 꼬리는 crc(uint32)뿐이다.
HEADER_BYTES = 12
FOOTER_BYTES = 4


def records(path: Path):
    """TFRecord 본문을 차례로 돌려준다. 끝이 잘린 기록은 **버린다**."""
    data = path.read_bytes()
    i, n = 0, len(data)
    while i + HEADER_BYTES <= n:
        (length,) = struct.unpack_from("<Q", data, i)
        i += HEADER_BYTES
        if i + length + FOOTER_BYTES > n:
            break                        # 쓰는 중에 잘린 마지막 기록
        yield data[i:i + length]
        i += length + FOOTER_BYTES


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    shift = out = 0
    while True:
        b = buf[i]
        i += 1
        out |= (b & 0x7F) << shift
        if not b & 0x80:
            return out, i
        shift += 7


def fields(buf: bytes):
    """protobuf 알맹이를 `(번호, 꼴, 값)`으로 차례로 돌려준다."""
    i, n = 0, len(buf)
    while i < n:
        key, i = _varint(buf, i)
        num, wire = key >> 3, key & 7
        if wire == 0:
            val, i = _varint(buf, i)
        elif wire == 1:
            val, i = buf[i:i + 8], i + 8
        elif wire == 2:
            ln, i = _varint(buf, i)
            val, i = buf[i:i + ln], i + ln
        elif wire == 5:
            val, i = buf[i:i + 4], i + 4
        else:
            raise ValueError(f"모르는 protobuf 꼴이다: {wire}")
        yield num, wire, val


def scalars(path: Path) -> dict[str, list[tuple[int | None, float]]]:
    """`{태그: [(step, 값), ...]}`. step이 없는 기록은 **뒤로 보낸다** (규칙 5)."""
    out: dict[str, list[tuple[int | None, float]]] = {}
    for rec in records(path):
        step = summary = None
        for num, wire, val in fields(rec):
            if num == 2 and wire == 0:
                step = val
            elif num == 5 and wire == 2:
                summary = val
        if summary is None:
            continue
        for num, wire, val in fields(summary):
            if num != 1 or wire != 2:
                continue
            tag = simple = None
            for vnum, vwire, vval in fields(val):
                if vnum == 1 and vwire == 2:
                    tag = vval.decode("utf-8", "replace")
                elif vnum == 2 and vwire == 5:
                    (simple,) = struct.unpack("<f", vval)
            if tag is not None and simple is not None:
                out.setdefault(tag, []).append((step, simple))
    for v in out.values():
        v.sort(key=lambda p: (p[0] is None, p[0]))
    return out


def last(path: Path, tag: str) -> float | None:
    """마지막 값. 태그가 없으면 `None`이고 **0으로 바꾸지 않는다** (규칙 5)."""
    v = scalars(path).get(tag)
    return None if not v else v[-1][1]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        return 2
    sc = scalars(Path(argv[0]))
    if len(argv) > 1:
        sc = {k: v for k, v in sc.items() if any(p in k for p in argv[1:])}
    print(json.dumps({k: v for k, v in sorted(sc.items())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
