# Licence decision (for the founder; nothing has been applied)

The public repository currently has **no LICENSE file on purpose**. Adding one is a legal choice only the copyright
holder can make. This note sets out the options and recommends one. Nothing in the repository applies any of them.

## What happens with no licence

Without a licence, the default is "all rights reserved". People may read the code on GitHub (the platform's terms let
them view and fork it inside GitHub) but may not copy, modify, redistribute or build on it in other ways. For a repository
whose purpose is to be examined, reproduced and cited, that undermines the point: researchers cannot lawfully reuse the
evaluation code, and some companies and universities forbid even looking at unlicensed code.

## Three separate things need three separate decisions

1. **Original code and documentation (yours to license).** `apex/`, `labs/`, `ops/`, `web/` (own code), `tests/`, `docs/`,
   the research reports and the agent role files.
2. **Third-party code and dependencies (not yours to relicense).** Python and npm dependencies keep their own licences
   (for example NumPy and SciPy under BSD-style licences, XGBoost under Apache-2.0, Next.js and React under MIT, IBM Plex
   fonts under the SIL Open Font Licence). Keep their notices; do not claim them under your licence.
3. **Data and derived data (usually not yours to relicense).** Raw data is not in the repository, and each source has its
   own terms (see `DATA_SOURCES.md` and `DATA_CATALOG.md`): some are permissive (nflverse and sportsdataverse CC BY 4.0,
   Chadwick Open Data Commons Attribution), some are share-alike and non-commercial (Jeff Sackmann tennis data and the
   Match Charting Project, CC BY-NC-SA 4.0), some are "facts only, not redistributed" (ESPN, NBA.com terms; NBA.com also bars
   gambling use), and Retrosheet requires a notice. A licence on your code does **not** change any of this. Derived files that
   embed or reproduce source data (predictions, exports, the leaderboard) may carry the source's conditions: in particular,
   outputs derived from CC BY-NC-SA data may need to be shared under the same terms and kept non-commercial. Until that is
   reviewed, license the code and prose, and say explicitly that data and derived data files are excluded.

## Options for the code

| Licence | Grants | Obligations | Notes |
|---|---|---|---|
| **MIT** | Use, copy, modify, sell, sublicense | Keep copyright and licence notice | Shortest and most familiar. No explicit patent grant. |
| **Apache-2.0** | Same, plus an express patent licence | Keep notices, state changes, include a NOTICE file; patent grant ends for anyone who sues over patents | Clear contributor terms; compatible with the main dependencies; a bit longer. |
| **BSD-3-Clause** | Like MIT, plus no endorsement by the author's name | Keep notice | Common in the scientific Python ecosystem. |
| **GPL-3.0 / AGPL-3.0** | Use and modify | Derivative works must stay open (AGPL covers network use) | Protects openness but deters reuse by companies and complicates combining with permissive code. |
| **PolyForm Noncommercial or CC BY-NC** | Non-commercial use only | | Not open source. Might look consistent with the non-commercial data, but it is unnecessary for the code and blocks citation by industry; CC licences are also not recommended for software. |
| **No licence** | Viewing and forking on GitHub only | | The current state. |

Docs and reports can be dual-licensed more liberally (for example CC BY 4.0) if you want them reusable with attribution.

## Recommendation: Apache-2.0 for the code, CC BY 4.0 for original prose, data excluded

Reasons:

- The goal is scrutiny and reuse; a permissive licence removes the obstacles for researchers and employers while keeping
  attribution.
- Apache-2.0 adds an explicit patent grant and clear contribution terms (section 5: contributions are under the same
  licence unless stated), which matters for a public repository that will accept pull requests.
- It is compatible with the main dependencies, whereas GPL-family licences would constrain how others combine the code.
- It states "no warranty and no liability", which supports the research-only and no-guarantee stance. (The README and
  SECURITY.md already say forecasts carry no guarantee and are not betting advice; the licence disclaimer reinforces that,
  but it is not a substitute for those statements.)
- MIT is a perfectly reasonable alternative if you prefer the shortest text; the practical difference is mostly the patent
  clause.

## Things to settle before choosing

- **Copyright holder name.** The notice needs a legal name or entity. Decide whether to use a personal name or a project name.
- **AI-assisted authorship.** The code was written by Claude Code agents under your direction (see the README). Copyright
  in wholly machine-generated material is unsettled and differs by jurisdiction (for example, US Copyright Office guidance
  requires human authorship for protection). Your direction, selection, review and editing give you a claim in the work as a
  whole, but you may want a lawyer's view before asserting more. A licence is still sensible: it states the terms on which
  you offer whatever rights exist.
- **Data review first.** Finish the `DATA_SOURCES.md` review (release engineering is writing it) and decide which derived
  files stay in the public repository. Then state in the LICENSE or README: "The licence applies to the code and
  documentation. Data files and derived data keep the terms of their sources."
- **Third-party notices.** Add a NOTICE or THIRD_PARTY file for required attributions (Retrosheet's notice, CC BY
  attributions, font licences if fonts are bundled).
- **Contributor terms.** Optionally add a Developer Certificate of Origin (`Signed-off-by`) requirement. Apache-2.0 section 5
  already covers inbound contributions under the same licence.

## To apply it (when you decide)

1. Add `LICENSE` (the unmodified licence text) and, for Apache-2.0, a `NOTICE`.
2. Set `license` in `pyproject.toml` and in `web/package.json` (currently `private: true`, which is fine).
3. Update the README licence section and `CONTRIBUTING.md`; add `ops/release/manifest.json` entries if the build whitelist needs
   `LICENSE` and `NOTICE` (they are already listed there).
