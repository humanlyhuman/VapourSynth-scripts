import vapoursynth as vs
from vsdehalo import dehalo_alpha, AlphaBlur
from vsrgtools import contrasharpening

__no_chroma = (0,)

### MASK HELPERS ###
__square     = (1, 1, 1, 1, 1, 1, 1, 1)
__horizontal = (0, 0, 0, 1, 1, 0, 0, 0)
__vertical   = (0, 1, 0, 0, 0, 0, 1, 0)
__both       = (0, 1, 0, 1, 1, 0, 1, 0)

RECTANGLE = 0
ELLIPSE   = 1
LOSANGE   = 2


def default(value, default_value):
    if value is None:
        return default_value
    return value


def _scale(value, bits):
    """Scale an 8-bit threshold value to the current bit depth."""
    if bits == 8:
        return value
    return value << (bits - 8)


def _grayscale(clip):
    """Return luma plane as a GRAY clip, replacing mvs.GrayScale."""
    core = vs.core
    return core.std.ShufflePlanes(clip, planes=0, colorfamily=vs.GRAY)


def _mk_coordinates_list(sw, sh, mode=RECTANGLE):
    assert sw >= 0 and sh >= 0, "sw, sh: must be > 0"
    assert 0 <= mode <= 2, "mode: 0 - rectangle, 1 - ellipse, 2 - losange"

    clist = []
    while sw > 0 or sh > 0:
        if sw > 0 and sh > 0:
            if mode == 2 or (mode == 1 and (sw % 3) != 1):
                coordinates = __both
            else:
                coordinates = __square
        elif sw > 0:
            coordinates = __horizontal
        elif sh > 0:
            coordinates = __vertical
        sw -= 1
        sh -= 1
        clist.append(coordinates)
    return clist


# mode: 0 to inpand, 1 to expand
def _xxpand(clip, xxpand_mode, sw=1, sh=None, thr=255, mode=RECTANGLE, planes=(0, 1, 2)):
    core = vs.core

    sh = default(sh, sw)

    assert xxpand_mode in (0, 1), "mode: 0 to inpand, 1 to expand"
    assert 0 <= thr <= 255, "thr: must be 0-255"
    assert sw >= 0, "sw: must be positive int"
    assert sh >= 0, "sh: must be positive int"

    bits = clip.format.bits_per_sample
    thr = _scale(thr, bits)
    func = core.std.Minimum if xxpand_mode == 0 else core.std.Maximum

    out = clip
    for coordinates in _mk_coordinates_list(sw, sh, mode=mode):
        out = func(out, planes=planes, threshold=thr, coordinates=coordinates)
    return out


def inpand(clip, *args, **kwargs):
    return _xxpand(clip, 0, *args, **kwargs)


def expand(clip, *args, **kwargs):
    return _xxpand(clip, 1, *args, **kwargs)


def fine_dehalo(
    clip,
    rx=2.0, ry=None,
    thmi=80, thma=128,
    thlimi=50, thlima=100,
    darkstr=1.0, brightstr=1.0,
    lowsens=50, highsens=50,
    ss=1.25,
    showmask=0,
    contra=False,
    excl=True,
    edgeproc=0.0,
):
    core = vs.core

    bits = clip.format.bits_per_sample
    smax = _scale(255, bits)

    thmi   = _scale(thmi,   bits)
    thma   = _scale(thma,   bits)
    thlimi = _scale(thlimi, bits)
    thlima = _scale(thlima, bits)

    ry   = default(ry, rx)
    rx_i = int(round(rx))
    ry_i = int(round(ry))

    # vsdehalo.dehalo_alpha replaces haf.DeHalo_alpha.
    # rx/ry are supplied via AlphaBlur; remaining params are identical.
    dehaloed = dehalo_alpha(
        clip,
        blur=AlphaBlur(rx, ry),
        darkstr=darkstr,
        brightstr=brightstr,
        lowsens=lowsens,
        highsens=highsens,
        ss=ss,
    )

    # Contrasharpening — vsrgtools.contrasharpening replaces haf.ContraSharpening.
    if contra:
        dehaloed = contrasharpening(dehaloed, clip)

    ### Main edges ###

    edges = core.std.Prewitt(clip, planes=__no_chroma)

    _strong_expr = "x {thmi} - {thmdiff} / {smax} *".format(
        thmi=thmi, thmdiff=(thma - thmi), smax=smax
    )
    strong = core.std.Expr([edges], expr=(_strong_expr, "", ""))

    large = expand(strong, rx_i, ry_i, planes=__no_chroma)

    ### Exclusion zones ###

    _light_expr = "x {thlimi} - {thlimdiff} / {smax} *".format(
        thlimi=thlimi, thlimdiff=(thlima - thlimi), smax=smax
    )
    light = core.std.Expr([edges], expr=(_light_expr, "", ""))

    shrink = expand(light, sw=rx_i, sh=ry_i, mode=ELLIPSE, planes=__no_chroma)
    shrink = core.std.Expr([shrink], expr=("x 4 *", "", ""))
    shrink = inpand(shrink, sw=rx_i, sh=rx_i, mode=ELLIPSE, planes=__no_chroma)

    shrink = core.rgvs.RemoveGrain(shrink, mode=(20, 0))
    shrink = core.rgvs.RemoveGrain(shrink, mode=(20, 0))

    ### Final mask building ###

    if excl:
        shr_med = core.std.Expr([strong, shrink], expr=("x y max", "", ""))
    else:
        shr_med = strong

    mask = core.std.Expr([large, shr_med], expr=("x y - 2 *", "", ""))

    if edgeproc > 0:
        _eproc_expr = "x y {eproc} * +".format(eproc=(edgeproc * 0.66))
        mask = core.std.Expr([mask, strong], expr=(_eproc_expr, "", ""))

    mask = core.rgvs.RemoveGrain(mask, (20, 0))
    mask = core.std.Expr([mask], expr=("x 2 *", "", ""))

    ### Masking ###
    if showmask == 1:
        return _grayscale(mask)
    elif showmask == 2:
        return _grayscale(shrink)
    elif showmask == 3:
        return _grayscale(edges)
    elif showmask == 4:
        return _grayscale(strong)
    elif showmask == 5:
        return _grayscale(light)
    elif showmask == 6:
        return _grayscale(large)
    elif showmask == 7:
        return _grayscale(shr_med)

    return core.std.MaskedMerge(clip, dehaloed, mask, planes=__no_chroma, first_plane=True)
