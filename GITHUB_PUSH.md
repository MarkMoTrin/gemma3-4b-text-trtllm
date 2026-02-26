# Push this repo to GitHub

The repo is initialized with one commit on branch `main`. The converted checkpoint (`gemma-3-4b-it-text/`) and `artifacts/` are in `.gitignore` and are not pushed.

## 1. Create a new repository on GitHub

- Go to [github.com/new](https://github.com/new).
- Choose a name (e.g. `gemma3-4b-trtllm` or `gemma3-4b-deployment`).
- Do **not** add a README, .gitignore, or license (this repo already has them).
- Create the repository.

## 2. Add remote and push

From this directory (`gemma3-4b-deployment`), run (replace `YOUR_USERNAME` and `REPO_NAME` with your GitHub username and repo name):

```bash
git remote add origin https://github.com/YOUR_USERNAME/REPO_NAME.git
git push -u origin main
```

Or with SSH:

```bash
git remote add origin git@github.com:YOUR_USERNAME/REPO_NAME.git
git push -u origin main
```

## 3. (Optional) Set your git identity

If you want your name/email on future commits:

```bash
git config user.name "Your Name"
git config user.email "your.email@example.com"
```

(Use `--global` to set for all repos.)
