# FlyWire Explorer

Explorer le **cerveau complet d'une mouche drosophile** — 139 262 neurones et 54,5 millions de
synapses — depuis ton ordinateur : chercher un neurone, voir qui lui parle et à qui il parle,
trouver le chemin entre deux neurones, et **simuler l'activité du cerveau entier**.

Les données viennent du connectome FlyWire (version publique 783). Le programme télécharge les
fichiers publics la première fois (environ 130 Mo) ; seul le dossier `docs/data/` contient un
petit extrait déjà calculé (environ 750 Ko) pour la page web.

## Installation (une fois)

Il faut Python 3.9 ou plus récent (sur Windows : <https://www.python.org/downloads/>, coche
« Add Python to PATH »).

```bash
pip install -r requirements.txt
python flywire_explorer.py telecharger
```

## Commandes

```bash
# Chiffres clés du connectome
python flywire_explorer.py info

# Chercher un neurone par type, nom ou bout d'identifiant
python flywire_explorer.py chercher DNp
python flywire_explorer.py chercher sugar

# Fiche d'un neurone ou d'un type : entrées et sorties principales
python flywire_explorer.py neurone DNp01
python flywire_explorer.py neurone 720575940660219265
python flywire_explorer.py neurone sugar --cote right

# Plus court chemin entre deux neurones ou deux types
python flywire_explorer.py chemin LPLC2 DNp01          # le moins d'étapes
python flywire_explorer.py chemin LPLC2 DNp01 --fort   # par les connexions les plus fortes

# Image du voisinage d'un neurone (PNG)
python flywire_explorer.py graphe DNp01 --cote right

# Simulation : on « goûte » du sucre et on regarde ce qui s'allume
python flywire_explorer.py simuler sugar sugar/low_salt --cote right
# … en ajoutant de l'amertume
python flywire_explorer.py simuler sugar sugar/low_salt --cote right --stimuler2 bitter --frequence2 150
# … ou en faisant taire un neurone
python flywire_explorer.py simuler sugar sugar/low_salt --cote right --silencer CB0248
```

Un neurone se désigne par son identifiant FlyWire (18 chiffres), son type (`DNp01`, `APL`,
`LPLC2`…) ou sa sous-classe (`sugar`, `bitter`, `water`…). Options utiles :

| Option | Effet |
| --- | --- |
| `--cote left/right` | garde un seul côté du cerveau |
| `--seuil 5` | ignore les connexions de moins de 5 synapses (défaut, convention FlyWire) |
| `--par-type` | regroupe les partenaires par type de cellule |
| `--top 30` | nombre de lignes affichées |
| `--essais 10`, `--duree 1000` | répétitions et durée (ms) d'une simulation |
| `--csv resultats.csv` | enregistre tous les taux de la simulation |

## Les carrefours du cerveau

```bash
python flywire_explorer.py carrefours
```

Le cerveau vu comme un réseau de transport. Les origines sont des neurones des sens (vue,
odorat, toucher et ouïe, goût, humidité et température) et les neurones qui remontent du
corps ; les destinations sont les neurones descendants et moteurs, qui commandent le corps.
Pour chaque trajet origine → destination, on prend le plus court chemin (connexions d'au moins
5 synapses), comme une matrice origine-destination. La « part du trafic » d'un neurone est la
part de ces plus courts chemins qui passent par lui (centralité d'intermédiarité, calculée sur
300 origines tirées au hasard par sens). Ensuite, on ferme les carrefours les plus chargés,
puis autant de neurones au hasard, et on regarde combien de trajets restent possibles.

Résultat : chaque sens a ses propres carrefours. L'odorat, l'humidité et la température passent
par des neurones du lobe antennaire, la vue par quelques relais visuels (MTe43, MeLp1), le
toucher, le goût et les signaux du corps par des neurones de la région sous la bouche (CB0442,
CB0137…). Le classement global est dominé par le lobe antennaire, parce que deux sens y passent. Fermer les 2 000 plus chargés fait passer les trajets possibles
d'environ 84 % à 71 %, et les trajets restants s'allongent d'environ 4 à 4,7 étapes ; fermer
2 000 neurones au hasard ne change presque rien. Comme un réseau routier bien maillé, le
cerveau contourne les fermetures. Le calcul prend quelques minutes.

## La simulation

C'est le modèle d'**intégration à fuite** de Shiu et al. (2024), réécrit en NumPy pur (pas
besoin de Brian 2) : chaque neurone accumule des charges et émet une impulsion au-delà d'un
seuil ; une impulsion pousse ses partenaires vers le haut (synapses excitatrices) ou vers le bas
(inhibitrices), proportionnellement au nombre de synapses, après 1,8 ms. Mêmes paramètres et
mêmes équations que le modèle d'origine ; seuls les signes des synapses changent (voir
ci-dessous). Une seconde simulée prend environ 15 à 30 s par essai sur un portable.

**Une correction importante.** Avec les signes d'origine du fichier de connexions (option
`--signes shiu`), la version 783 s'emballe : ces signes contredisent la prédiction des
annotations FlyWire pour environ 4 % des neurones, dont une quarantaine d'interneurones du lobe
antennaire prédits GABA ou glutamate mais marqués excitateurs. Ils s'excitent en boucle et des
milliers de neurones finissent par tirer au maximum. Par défaut, le programme recalcule donc les
signes à partir des annotations : le neurotransmetteur **établi expérimentalement** (colonne
`known_nt`) quand il est connu, la prédiction (`top_nt`) sinon. ACh et neuromodulateurs
excitent ; GABA, glutamate et histamine inhibent. Avec cette correction, stimuler les
récepteurs du sucre active bien MN9, le neurone moteur de la trompe, comme dans l'article
(qui utilisait la version 630), et ajouter de l'amertume l'éteint. Limites : le glutamate
n'est pas toujours inhibiteur, et quelques récepteurs du sucre prédits glutamate deviennent
inhibiteurs.

Ce modèle reste très simplifié : pas de jonctions électriques, pas de neuromodulation, tous les
neurones identiques. Il donne des pistes, pas des certitudes.

## La page web

`docs/` contient une page qui rassemble tout : le cerveau en 3D, la mouche, des neurones
vedettes et leurs connexions, et les simulations animées. Pour la régénérer avec tes propres
réglages :

```bash
python flywire_explorer.py exporter-page
cd docs && python -m http.server 8000     # puis ouvre http://localhost:8000
```

## Sources et crédits

Les données appartiennent à leurs auteurs : le code de ce dépôt est sous licence MIT, mais pas
les données. Les fichiers de `docs/data/` sont des extraits dérivés des données FlyWire
(positions, types, nombres de synapses). Si tu utilises ces données, cite :

- Dorkenwald, S. et al. (2024). *Neuronal wiring diagram of an adult brain.* Nature 634, 124–138.
- Schlegel, P. et al. (2024). *Whole-brain annotation and multi-connectome cell typing of Drosophila.* Nature 634, 139–152.
- Shiu, P. K. et al. (2024). *A Drosophila computational brain model reveals sensorimotor processing.* Nature 634, 210–219.

Fichiers téléchargés (épinglés sur un commit précis) :

- connexions : [philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model), `Connectivity_783.parquet` (licence MIT)
- annotations : [flyconnectome/flywire_annotations](https://github.com/flyconnectome/flywire_annotations), `Supplemental_file1_neuron_annotations.tsv`

Pour aller plus loin : [FlyWire Codex](https://codex.flywire.ai) permet de voir chaque neurone
en 3D dans le navigateur.

## Licences

- **Code** (`*.py`, `docs/index.html`) : licence MIT, voir `LICENSE`.
- **Données FlyWire** : licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), FlyWire
  Consortium, données de connectivité v783, DOI [10.5281/zenodo.10676866](https://doi.org/10.5281/zenodo.10676866).
  Les extraits de `docs/data/` en sont dérivés et restent sous CC BY 4.0 : cite Dorkenwald et al.
  (2024) pour le connectome et Schlegel et al. (2024) pour les annotations (types, classes,
  neurotransmetteurs).
- **Annotations** : le dépôt flyconnectome/flywire_annotations ne contient pas de fichier de
  licence propre ; ses auteurs demandent de citer Schlegel et al. (2024).
- **Modèle de simulation** : d'après Shiu et al. (2024) ; leur dépôt philshiu/Drosophila_brain_model
  est sous licence MIT.
