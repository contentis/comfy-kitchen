from ..constants import HEAD_DIM, QK_CHANNELS, QK_SCALE_ATOMS, key_tiles

SK_OFF = 0
SKSF_OFF = (QK_CHANNELS // 32) * 128 * 16
SV_OFF = SKSF_OFF + QK_SCALE_ATOMS * 512
SVSF_OFF = SV_OFF + 4 * HEAD_DIM * 16
SVM_OFF = SVSF_OFF + 2 * 512
IMG_NOVM = SVM_OFF
STAGE = SVM_OFF + 16 * 2 * HEAD_DIM

NWARPS = 8
NTHREADS = 32 * NWARPS
PART_BYTES = 272
RECORD_BYTES = 2 * NTHREADS * PART_BYTES
ENCODE_THREADS = 256


def launch_plan(batch, sequence, heads, sms):
    tiles = key_tiles(sequence)
    bh = batch * heads
    units = bh * tiles
    spare = max(sms - bh, 16)
    qk_items = 2 * units
    qk_ctas = min(qk_items, sms)
    v_ctas = min(units, 2 * sms)
    encode_ctas = min((qk_items * QK_CHANNELS + ENCODE_THREADS - 1) // ENCODE_THREADS, 8 * sms)
    split = units % sms if tiles >= 24 else 0
    middle = 4 * ((tiles + 4) // 8) if split else 0
    image_fusion = (
        sms >= 84
        and batch == 1
        and 4096 <= sequence <= 8704
        and heads <= 48
        and 5 * heads <= 3 * sms
    )
    fused = (4 * bh <= sms or image_fusion) and bh + spare <= sms
    return spare, qk_ctas, v_ctas, encode_ctas, units - split, split, middle, int(fused)
