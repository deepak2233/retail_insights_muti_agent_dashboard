#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
printf '%s\n' 'Choose a provider: google, openai or groq'
read -r provider
case "$provider" in
  google|openai|groq) ;;
  *) printf '%s\n' 'Unknown provider' >&2; exit 1 ;;
esac
read -rs -p "API key for this process only: " key
printf '\n'
[[ -n "$key" ]] || exit 1
export LLM_PROVIDER="$provider"
export "${provider^^}_API_KEY=$key"
exec python -m streamlit run app.py --server.address 127.0.0.1
