"""The HTML reader links every proof to the results it cites."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

READER = Path("textbooks/deep-learning/reader")
PAGES = (
    "index.html",
    "ch01.html",
    "ch02.html",
    "ch03.html",
    "ch04.html",
    "ch05.html",
    "ch06.html",
    "ch07.html",
    "ch08.html",
    "ch09.html",
    "ch10.html",
    "ch11.html",
    "ch12.html",
    "ch13.html",
    "ch14.html",
    "ch15.html",
    "ch16.html",
    "ch17.html",
    "ch18.html",
    "ch19.html",
    "ch20.html",
)
PROOFS = (
    "proof-cauchy-schwarz",
    "proof-sphere-stationarity",
    "proof-distinct-eigenvectors",
    "proof-spectral",
    "proof-svd",
    "proof-pseudoinverse",
    "proof-trace-cycle",
    "proof-eckart-young",
    "proof-det-eigenvalues",
    "proof-pca",
    "proof-chain-rule",
    "proof-linearity",
    "proof-variance",
    "proof-covariance-bound",
    "proof-gaussian-norm",
    "proof-bayes",
    "proof-posterior",
    "proof-log-inequality",
    "proof-gibbs",
    "proof-gaussian-kl",
    "proof-log-sum-exp",
    "proof-condition",
    "proof-descent-direction",
    "proof-lagrange",
    "proof-normal-equations",
    "proof-newton",
    "proof-bias-variance",
    "proof-gaussian-mle",
    "proof-linear-regression-mle",
    "proof-mle-kl",
    "proof-softmax",
    "proof-logistic",
    "proof-sgd-unbiased",
    "proof-xor",
    "proof-softmax-grad",
    "proof-relu-pwl",
    "proof-backprop",
    "proof-l2-map",
    "proof-l2-shrink",
    "proof-l1-soft",
    "proof-early-stopping-l2",
    "proof-bagging-variance",
    "proof-dropout-scale",
    "proof-descent-lemma",
    "proof-gd-rate",
    "proof-momentum",
    "proof-heavy-ball",
    "proof-xavier",
    "proof-adam-bias",
    "proof-scale-invariance",
    "proof-conv-toeplitz",
    "proof-conv-equivariance",
    "proof-pool-invariance",
    "proof-conv-prior",
    "proof-bptt",
    "proof-vanish",
    "proof-lstm-additive",
    "proof-attention-scale",
    "proof-attention-equivariance",
    "proof-test-reuse",
    "proof-data-parallel",
    "proof-ppca-marginal",
    "proof-ppca-mle",
    "proof-factor-covariance",
    "proof-ica",
    "proof-sparse-coding",
    "proof-linear-ae",
    "proof-tweedie",
    "proof-distributed",
    "proof-depth-efficiency",
    "proof-chain-ci",
    "proof-importance",
    "proof-detailed-balance",
    "proof-mh",
    "proof-gibbs-sample",
    "proof-mixing",
    "proof-two-phase",
    "proof-cd-bias",
    "proof-score-matching",
    "proof-dsm",
    "proof-nce",
    "proof-elbo",
    "proof-em",
    "proof-mean-field",
    "proof-rbm-cond",
    "proof-reparam",
    "proof-vae",
    "proof-gan",
    "proof-diffusion-marginal",
    "proof-diffusion-loss",
)


class _PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: set[str] = set()
        self.duplicate_ids: list[str] = []
        self.proof_stack: list[str | None] = []
        self.link_depth = 0
        self.edges: list[tuple[str, str, str]] = []
        self.hrefs: list[str] = []
        self.has_theme = False
        self.has_css = False
        self.has_js = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr = {key: value or "" for key, value in attrs}
        element_id = attr.get("id", "")
        if element_id:
            if element_id in self.ids:
                self.duplicate_ids.append(element_id)
            self.ids.add(element_id)
        classes = set(attr.get("class", "").split())
        if tag == "details" and "proof" in classes:
            self.proof_stack.append(element_id)
        if "proof-links" in classes:
            self.link_depth += 1
        if tag == "a":
            href = attr.get("href", "")
            self.hrefs.append(href)
            if self.link_depth and self.proof_stack:
                self.edges.append((self.proof_stack[-1] or "", attr.get("rel", ""), href))
        if element_id == "theme-toggle":
            self.has_theme = True
        if tag == "link" and attr.get("href") == "assets/style.css":
            self.has_css = True
        if tag == "script" and attr.get("src") == "assets/reader.js":
            self.has_js = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "div" and self.link_depth:
            self.link_depth -= 1
        elif tag == "details" and self.proof_stack:
            self.proof_stack.pop()


def _parse(name: str) -> _PageParser:
    parser = _PageParser()
    parser.feed((READER / name).read_text(encoding="utf-8"))
    parser.close()
    return parser


def _target(page: str, href: str) -> tuple[str, str | None] | None:
    if href.startswith(("http://", "https://", "mailto:")):
        return None
    if href.startswith("#"):
        return page, href[1:]
    path, _, fragment = href.partition("#")
    return path, fragment or None


def _proof_home(parsed: dict[str, _PageParser]) -> dict[str, str]:
    home: dict[str, str] = {}
    for name, page in parsed.items():
        assert page.has_theme, name
        assert page.has_css, name
        assert page.has_js, name
        assert page.duplicate_ids == [], (name, page.duplicate_ids)
        for proof_id, _rel, _href in page.edges:
            assert proof_id.startswith("proof-")
            home[proof_id] = name
    return home


def _check_hrefs(parsed: dict[str, _PageParser]) -> None:
    for name, page in parsed.items():
        for href in page.hrefs:
            target = _target(name, href)
            if target is None:
                continue
            target_page, fragment = target
            assert (READER / target_page).is_file(), href
            if fragment is not None:
                assert fragment in parsed[target_page].ids, href


def _proof_edges(
    parsed: dict[str, _PageParser],
) -> tuple[set[tuple[str, str]], set[tuple[str, str]], set[tuple[str, str]]]:
    uses: set[tuple[str, str]] = set()
    used_by: set[tuple[str, str]] = set()
    see: set[tuple[str, str]] = set()
    buckets = {"uses": uses, "used-by": used_by, "see": see}
    for name, page in parsed.items():
        for proof_id, rel, href in page.edges:
            target = _target(name, href)
            assert target is not None, href
            _target_page, fragment = target
            assert fragment, href
            assert rel in buckets, (proof_id, rel)
            buckets[rel].add((proof_id, fragment))
    return uses, used_by, see


def _check_edge_symmetry(uses: set[tuple[str, str]], used_by: set[tuple[str, str]], see: set[tuple[str, str]]) -> None:
    for source, dest in uses:
        assert (dest, source) in used_by, (source, dest)
    for source, dest in used_by:
        assert (dest, source) in uses, (source, dest)
    for source, dest in see:
        assert source != dest
        assert (dest, source) in see, (source, dest)


def test_reader_pages_share_a_theme_and_resolve_proof_links() -> None:
    parsed = {name: _parse(name) for name in PAGES}
    proof_home = _proof_home(parsed)
    assert tuple(sorted(proof_home)) == tuple(sorted(PROOFS))

    _check_hrefs(parsed)
    uses, used_by, see = _proof_edges(parsed)
    _check_edge_symmetry(uses, used_by, see)

    linked = {proof_id for proof_id, _dest in uses | used_by | see}
    assert linked == set(PROOFS)


def test_figure_labels_do_not_use_tex() -> None:
    """KaTeX inserts HTML into SVG text, which browsers do not draw."""
    label = re.compile(r"<text[^>]*>(.*?)</text>", re.DOTALL)
    for name in PAGES:
        for text in label.findall((READER / name).read_text(encoding="utf-8")):
            assert "\\(" not in text, (name, text)


def test_theorem_and_proof_numbers_match() -> None:
    """Each proof follows its statement, and both carry the same number."""
    pair = re.compile(
        r'<p class="box-label">Theorem ([\d.]+)</p>(?:(?!</div>).)*</div>\s*'
        r'<details class="proof" id="proof-[^"]+">\s*<summary>\s*<span class="box-label">Proof ([\d.]+)<',
        re.DOTALL,
    )
    pairs = [match for name in PAGES for match in pair.findall((READER / name).read_text(encoding="utf-8"))]
    assert len(pairs) == len(PROOFS)
    for theorem, proof in pairs:
        assert theorem == proof
