# PS-LLM — Prompt Studio

**Tagline:** From ideas to execution-ready prompts.

A responsive browser-based UI for the Prompt Intelligence Model (PIM).

## Included
- Responsive prompt workspace and PS-LLM identity
- Left-side activity history; sessions reopen from browser storage
- Domain, intent and complexity controls
- Copy generated prompt
- Local demo mode reflecting PIM v1.5.2 prompt structure
- Optional connection to a reachable PIM v1.6 API at `/v1/process`
- GitHub Actions deployment to GitHub Pages

## API connection
Open Settings and enter a publicly reachable API base URL. The backend must allow the website origin via CORS. A Colab `127.0.0.1` address is only available inside that Colab runtime and cannot be used by a public GitHub Pages website. Without an API URL, the interface uses its transparent local rule-based demo mode.

## Deployment
Set repository Settings → Pages → Build and deployment → Source to **GitHub Actions**. Pushes to `main` and manual workflow runs deploy the static site.
