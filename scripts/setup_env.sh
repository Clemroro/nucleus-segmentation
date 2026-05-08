#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# setup_env.sh — Crée et configure l'environnement virtuel Python du projet
# Usage : bash scripts/setup_env.sh
# ─────────────────────────────────────────────────────────────────────────────
set -e

VENV_DIR="venv"
PYTHON="python3"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  🧬 Nucleus Segmentation — Setup environnement"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# Vérification Python
if ! command -v $PYTHON &>/dev/null; then
    echo "❌ python3 introuvable. Installez Python 3.10+."
    exit 1
fi
echo "✅ Python détecté : $($PYTHON --version)"

# Création du venv
if [ -d "$VENV_DIR" ]; then
    echo "⚠️  Le dossier '$VENV_DIR' existe déjà. Suppression..."
    rm -rf "$VENV_DIR"
fi

echo "📦 Création de l'environnement virtuel dans ./$VENV_DIR ..."
$PYTHON -m venv $VENV_DIR

# Activation
source $VENV_DIR/bin/activate

# Mise à jour pip
echo "⬆️  Mise à jour de pip..."
pip install --upgrade pip --quiet

# Installation des dépendances
echo "📥 Installation des dépendances depuis requirements.txt..."
pip install -r requirements.txt

# Création des dossiers data si absents
mkdir -p data/raw data/processed outputs/checkpoints outputs/submissions outputs/figures
touch data/.gitkeep outputs/submissions/.gitkeep

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  ✅ Environnement prêt !"
echo ""
echo "  Pour activer : source venv/bin/activate"
echo "  Pour lancer Jupyter : jupyter notebook notebooks/"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
