"""DreamZero attention backend: cuDNN vs vendored FA2 parity + graphs.

Needs CUDA and the vendored flash_rt_fa2 build; skipped otherwise.
The CPU-only routing/spec/launch-order coverage lives in
test_dreamzero_sm90_routing.py.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs CUDA")


@pytest.fixture(scope="module")
def backend():
    from flash_rt.hardware.rtx.attn_backend_dreamzero import (
        DreamzeroAttnBackend,
        make_dreamzero_attention_spec,
    )
    try:
        be = DreamzeroAttnBackend(make_dreamzero_attention_spec())
    except RuntimeError as e:  # vendored FA2 not built
        pytest.skip(f"vendored FA2 unavailable: {e}")
    yield be
    del be
    torch.cuda.empty_cache()


def _fill(be, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    for t in (be._sq, be._cq):
        t.normal_(generator=g)
    for slabs in (be._ck, be._cv, be._ck_txt, be._cv_txt,
                  be._ck_img, be._cv_img):
        for t in slabs:
            t.normal_(generator=g)


def _o_slab(be, site):
    from flash_rt.hardware.rtx.attn_backend_dreamzero import (
        SITE_CIMG, SITE_CTXT, SITE_SELF,
    )
    return {SITE_SELF: be._so, SITE_CTXT: be._co, SITE_CIMG: be._co2}[site]


def test_cudnn_matches_fa2_all_sites(backend):
    from flash_rt.hardware.rtx.attn_backend_dreamzero import (
        SITE_CIMG, SITE_CTXT, SITE_SELF,
    )
    be = backend
    if be._attn_impl != "cudnn":
        pytest.skip("cuDNN SDPA unavailable")
    _fill(be)
    cases = [(SITE_SELF, 1809, 2689), (SITE_SELF, 1760, 880),
             (SITE_CTXT, 1809, 512), (SITE_CIMG, 1809, 257)]
    for site, q_seq, kv_seq in cases:
        for branch in (0, 1):
            outs = {}
            for impl in ("cudnn", "fa2"):
                be._attn_impl = impl
                be.run(site, 3, q_seq, kv_seq=kv_seq, branch=branch)
                outs[impl] = _o_slab(be, site)[:q_seq].clone()
            a, b = outs["cudnn"].float(), outs["fa2"].float()
            cos = torch.nn.functional.cosine_similarity(
                a.flatten(), b.flatten(), dim=0).item()
            assert cos > 0.999, (site, branch, cos)
            assert (a - b).abs().max().item() < 0.05, (site, branch)
    be._attn_impl = "cudnn"


def test_cudnn_graph_replay_bit_exact(backend):
    from flash_rt.hardware.rtx.attn_backend_dreamzero import SITE_SELF
    be = backend
    if be._attn_impl != "cudnn":
        pytest.skip("cuDNN SDPA unavailable")
    _fill(be)
    q_seq, kv_seq = 1809, 2689
    be.run(SITE_SELF, 0, q_seq, kv_seq=kv_seq)
    torch.cuda.synchronize()
    ref = be._so[:q_seq].clone()

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            be.run(SITE_SELF, 0, q_seq, kv_seq=kv_seq, stream=s.cuda_stream)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            be.run(SITE_SELF, 0, q_seq, kv_seq=kv_seq, stream=s.cuda_stream)
    be._so.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(be._so[:q_seq], ref)

    # Replay reads the live slabs: new Q must change the output exactly
    # as an eager run on the same inputs does.
    be._sq.normal_(generator=torch.Generator(device="cuda").manual_seed(7))
    g.replay()
    torch.cuda.synchronize()
    got = be._so[:q_seq].clone()
    be.run(SITE_SELF, 0, q_seq, kv_seq=kv_seq)
    torch.cuda.synchronize()
    assert torch.equal(got, be._so[:q_seq])


def test_env_override_and_probe(backend, monkeypatch):
    be = backend
    monkeypatch.setenv("FLASH_RT_DREAMZERO_ATTN", "fa2")
    assert be._select_impl() == "fa2"
    monkeypatch.setenv("FLASH_RT_DREAMZERO_ATTN", "cudnn")
    assert be._select_impl() == "cudnn"
    monkeypatch.setenv("FLASH_RT_DREAMZERO_ATTN", "auto")
    assert be._select_impl() in ("cudnn", "fa2")
    monkeypatch.setenv("FLASH_RT_DREAMZERO_ATTN", "flash3")
    with pytest.raises(ValueError):
        be._select_impl()