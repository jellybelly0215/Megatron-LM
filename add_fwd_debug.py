#!/usr/bin/env python3
"""
ZB-V forward-output 디버그 삽입 스크립트.

do_forward의 forward_step 직후에 output_tensor의 norm을 출력하는 한 줄을 넣는다.
- PIPELINE_SCHEDULE == 'zb_v' 이고 mb==0 인 경우만 출력 (로그 폭발 방지)
- chunk0 / chunk1 forward output이 정상 크기인지, 어느 chunk가 폭발하는지 확인용
- 형식 지정자 없이 str()로만 조립 (이전 f-string :.3e None 충돌 회피)

사용:
    python3 add_fwd_debug.py          # 삽입
    python3 add_fwd_debug.py --remove # 제거
"""
import sys

F = 'megatron/core/pipeline_parallel/schedules.py'

ANCHOR = (
    "            is_last_stage=(chunk == 1 and is_first),     # loss at chunk1@rank0\n"
    "        )\n"
    "        nonlocal total_num_tokens"
)

DEBUG = (
    "            is_last_stage=(chunk == 1 and is_first),     # loss at chunk1@rank0\n"
    "        )\n"
    "        import os as _os\n"
    "        if _os.environ.get('PIPELINE_SCHEDULE') == 'zb_v' and mb == 0:\n"
    "            _ot = output_tensor[0] if isinstance(output_tensor, list) else output_tensor\n"
    "            _n = -1.0 if (_ot is None or not hasattr(_ot, 'float')) else float(_ot.float().norm())\n"
    "            print('ZBV-FWD rank=' + str(pp_rank) + ' chunk=' + str(chunk) +\n"
    "                  ' mb=' + str(mb) + ' out_norm=' + str(_n), flush=True)\n"
    "        nonlocal total_num_tokens"
)


def main():
    remove = '--remove' in sys.argv
    s = open(F).read()

    if remove:
        if DEBUG in s:
            s = s.replace(DEBUG, ANCHOR, 1)
            open(F, 'w').write(s)
            print("ZBV-FWD debug REMOVED")
        elif 'ZBV-FWD' in s:
            print("WARNING: 'ZBV-FWD' 흔적은 있으나 정확한 블록이 안 맞음. 수동 확인 필요.")
        else:
            print("nothing to remove (clean)")
        return

    # insert
    if 'ZBV-FWD' in s:
        print("already inserted (skip)")
        return
    if ANCHOR not in s:
        print("ERROR: anchor not found. do_forward의 forward_step 직후 구조가 바뀐 듯. 수동 확인 필요.")
        sys.exit(1)
    s = s.replace(ANCHOR, DEBUG, 1)
    open(F, 'w').write(s)
    print("ZBV-FWD debug INSERTED")


if __name__ == '__main__':
    main()