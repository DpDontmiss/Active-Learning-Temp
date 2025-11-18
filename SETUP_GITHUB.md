# Setting up GitHub Repository

Your project is ready to push to GitHub! Follow these steps:

## Step 1: Create a new repository on GitHub

1. Go to https://github.com/new
2. Repository name: `materials-active-learning` (or your preferred name)
3. Description: "Active Learning for Materials Discovery using GNNs and Bayesian Optimization"
4. Choose **Public** or **Private**
5. **DO NOT** initialize with README, .gitignore, or license (we already have these)
6. Click "Create repository"

## Step 2: Push your code to GitHub

After creating the repository, GitHub will show you commands. Use these:

```bash
# Add the remote (replace YOUR_USERNAME with your GitHub username)
git remote add origin https://github.com/YOUR_USERNAME/materials-active-learning.git

# Rename branch to main if needed (should already be main)
git branch -M main

# Push your code
git push -u origin main
```

## Alternative: Using SSH

If you prefer SSH:

```bash
git remote add origin git@github.com:YOUR_USERNAME/materials-active-learning.git
git branch -M main
git push -u origin main
```

## Step 3: Verify

1. Go to your repository on GitHub
2. You should see all your files
3. The README.md will display automatically

## Optional: Add topics/tags

On your GitHub repo page, click the gear icon next to "About" and add topics like:
- `machine-learning`
- `materials-science`
- `active-learning`
- `graph-neural-networks`
- `pytorch`
- `materials-project`

## Optional: Add a license

If you want to add a license (e.g., MIT):

```bash
# Create LICENSE file
# Then:
git add LICENSE
git commit -m "Add MIT license"
git push
```

## Your repository is ready! 🎉

