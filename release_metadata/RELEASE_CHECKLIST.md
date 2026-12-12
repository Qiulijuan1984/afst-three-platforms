# Public-release checklist

This package is organized for a GitHub repository and Release attachment. It has **not** been uploaded, tagged, assigned a DOI, or legally released under a license by this packaging step.

Complete these author-controlled items before publication:

- [ ] Choose and add an actual `LICENSE` file. Until then, no open-source license should be implied.
- [ ] Replace the citation template with a finalized `CITATION.cff`; verify every author and affiliation against the paper.
- [ ] For double-anonymous review, confirm whether the repository must be anonymized. Review source comments, commit history, repository owner, screenshots, and Release assets—not only the manuscript.
- [ ] Create a clean repository from this directory; do not include internal audit documents, manuscript-edit recommendations, failed candidates, or local absolute paths.
- [ ] Run `python verify_release.py --full` on the exact release commit and retain the output.
- [ ] Confirm the GitHub Actions workflow completes on a fresh runner.
- [ ] Choose a release tag (for example, a semantic version) only after validation; do not reuse an old tag for changed code.
- [ ] Attach the public ZIP and its SHA-256 file to the Release. Do not attach the internal handoff ZIP.
- [ ] If a DOI is desired, archive the exact release through the chosen repository service and verify that the archived files match the Release.
- [ ] Insert the real repository URL/DOI into the manuscript only after those identifiers exist.
- [ ] Ensure claims about real-image corpora, optional deep-learning experiments, and single-file executables are supported by separate materials if those claims remain in the paper.

Suggested local Git sequence after all placeholders are resolved:

```bash
git init
git add .
git commit -m "Release three-platform AFST digital twins"
git tag -a <confirmed-version> -m "<confirmed-release-title>"
```

The angle-bracket fields are placeholders, not commands to run unchanged.
