# Creates the public GitHub repository, pushes main + tags (freeze-1, v1.0.0) and creates release v1.0.0.
# Run from this folder in PowerShell:  .\publish_to_github.ps1
gh repo create sandlerleon/experience-informed-structural-fusion --public --description "Experience-Informed Structural Fusion Processing (EI-SFP): memory-grounded structural perception and act/explore/verify/escalate control for learned surrogates" --source . --remote origin --push
git push origin --tags
gh release create v1.0.0 --title "v1.0.0" --notes "Code, pre-registration (tag freeze-1), confirmatory and post hoc results, figures and manuscript source. All data simulated; supported and unsupported hypotheses are both reported."
