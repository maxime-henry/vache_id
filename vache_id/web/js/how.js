import { s } from "./charts.js";
import { h } from "./core.js";

function flow(steps) {
  return h("ol", { class: "flow" }, steps.map(([name, detail, tone]) =>
    h("li", { class: `flow-step ${tone ?? ""}` }, h("b", {}, name), h("span", {}, detail))));
}

function card(title, lead, ...content) {
  return h("article", { class: "card flow-card" }, h("h3", {}, title), h("p", { class: "caption" }, lead), content);
}

function more(summary, ...content) {
  return h("details", { class: "explain" }, h("summary", {}, summary), h("div", { class: "explain-body" }, content));
}

const p = (...content) => h("p", {}, content);
const math = (...content) => h("div", { class: "formula" }, content);
const sub = (text) => h("sub", {}, text);
const sup = (text) => h("sup", {}, text);
const list = (...items) => h("ul", {}, items.map((item) => h("li", {}, item)));
const term = (text) => h("b", {}, text);

function box(x, y, width, height, lines, tone = "gray") {
  const top = y + height / 2 - (lines.length - 1) * 8;
  return s("g", { class: `node ${tone}` },
    s("rect", { x, y, width, height, rx: 10 }),
    lines.map((line, index) => s("text", {
      x: x + width / 2, y: top + index * 16, class: index === 0 ? "node-title" : "node-text",
      "text-anchor": "middle", "dominant-baseline": "middle",
    }, line)));
}

function arrow(points, { dashed = false, label, at } = {}) {
  return s("g", { class: dashed ? "edge dashed" : "edge" },
    s("polyline", { points: points.map((point) => point.join(",")).join(" "), "marker-end": "url(#arrow)" }),
    label ? s("text", { x: at[0], y: at[1], "text-anchor": "middle", class: "edge-label" }, label) : null);
}

function defs() {
  return s("defs", {}, s("marker", {
    id: "arrow", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse",
  }, s("path", { d: "M0,0 L10,5 L0,10 z" })));
}

function dinoDiagram() {
  return s("svg", { viewBox: "0 0 860 330", class: "diagram", role: "img",
    "aria-label": "Auto-distillation DINOv2 : un teacher EMA et un student reçoivent des vues différentes de la même image" },
  defs(),
  box(10, 135, 100, 60, ["Image", "sans étiquette"]),
  box(150, 20, 170, 70, ["2 crops globales", "224 px, 32–100 % de l'image", "(teacher)"], "blue"),
  box(150, 240, 170, 70, ["2 globales + 8 locales", "~98 px, 5–32 % de l'image", "patches masqués (iBOT)"], "orange"),
  box(360, 20, 160, 70, ["Teacher ViT", "poids = EMA du student", "pas de gradient"], "blue"),
  box(360, 240, 160, 70, ["Student ViT", "entraîné par", "descente de gradient"], "orange"),
  box(560, 20, 150, 70, ["Head + softmax", "température basse", "centrage Sinkhorn-Knopp"], "blue"),
  box(560, 240, 150, 70, ["Head + softmax", "distribution sur", "K prototypes"], "orange"),
  box(740, 120, 110, 90, ["Loss", "DINO ([CLS])", "+ iBOT (patches)", "+ KoLeo"], "green"),
  arrow([[110, 150], [130, 150], [130, 55], [148, 55]]),
  arrow([[110, 180], [130, 180], [130, 275], [148, 275]]),
  arrow([[320, 55], [358, 55]]),
  arrow([[320, 275], [358, 275]]),
  arrow([[520, 55], [558, 55]]),
  arrow([[520, 275], [558, 275]]),
  arrow([[710, 55], [795, 55], [795, 118]], { label: "cible p_t", at: [752, 45] }),
  arrow([[710, 275], [795, 275], [795, 212]], { label: "prédiction p_s", at: [752, 295] }),
  arrow([[440, 238], [440, 92]], { dashed: true, label: "θt ← λ·θt + (1 − λ)·θs", at: [440, 170] }),
  arrow([[740, 200], [660, 200], [660, 222], [522, 222], [522, 238]], { dashed: true, label: "gradient", at: [690, 192] }),
  );
}

function tripletDiagram() {
  const anchor = [150, 130];
  const positive = [255, 70];
  const negative = [235, 175];
  return s("svg", { viewBox: "0 0 420 250", class: "diagram triplet", role: "img",
    "aria-label": "Triplet loss : l'ancre est rapprochée de son positif le plus éloigné et éloignée de son négatif le plus proche" },
  defs(),
  s("circle", { cx: 150, cy: 130, r: 105, class: "margin-ring" }),
  arrow([anchor, [positive[0] - 9, positive[1] + 5]], { label: "d(a, p) ↓ rapprocher", at: [178, 82] }),
  arrow([anchor, [negative[0] - 9, negative[1] - 4]], { label: "d(a, n) ↑ éloigner", at: [175, 182] }),
  s("circle", { cx: anchor[0], cy: anchor[1], r: 8, class: "dot blue" }),
  s("circle", { cx: positive[0], cy: positive[1], r: 8, class: "dot blue hollow" }),
  s("circle", { cx: negative[0], cy: negative[1], r: 8, class: "dot orange" }),
  s("circle", { cx: 110, cy: 100, r: 5, class: "dot blue faded" }),
  s("circle", { cx: 125, cy: 160, r: 5, class: "dot blue faded" }),
  s("circle", { cx: 330, cy: 200, r: 5, class: "dot orange faded" }),
  s("circle", { cx: 345, cy: 90, r: 5, class: "dot orange faded" }),
  s("text", { x: anchor[0] - 14, y: anchor[1] + 4, "text-anchor": "end", class: "node-title" }, "ancre a"),
  s("text", { x: positive[0] + 14, y: positive[1] + 4, class: "node-text" }, "positif le plus loin p"),
  s("text", { x: negative[0] + 14, y: negative[1] + 4, class: "node-text" }, "négatif le plus proche n"),
  s("text", { x: 20, y: 240, class: "edge-label" }, "Objectif : d(a, n) ≥ d(a, p) + m"),
  );
}

function backboneTable() {
  const rows = [
    ["DINOv2 ViT-S/14", "Auto-supervisé (DINO + iBOT + KoLeo), puis distillé depuis ViT-g/14", "LVD-142M : 142 M d'images, aucune étiquette", "21 M", "384"],
    ["DINOv3 ViT-S/16", "Auto-supervisé, distillé depuis DINOv3 ViT-7B", "LVD-1689M : 1,69 Md d'images du Web", "21,6 M", "384"],
    ["ResNet-50", "Supervisé : classification en 1 000 classes (recette torchvision V2)", "ImageNet-1k : 1,28 M d'images étiquetées", "25 M", "2 048"],
    ["ViT-B/16", "Supervisé avec forte régularisation (AugReg), puis fine-tuning ImageNet-1k", "ImageNet-21k : 14 M d'images, ~21 000 classes", "86 M", "768"],
  ];
  return h("div", { class: "table-wrap" }, h("table", { class: "compare-table" },
    h("thead", {}, h("tr", {}, ["Backbone", "Pré-entraînement", "Données", "Paramètres", "Features"].map((label) => h("th", {}, label)))),
    h("tbody", {}, rows.map((row) => h("tr", {}, row.map((cell) => h("td", {}, cell)))))));
}

const REFERENCES = [
  ["Oquab et al., 2023", "DINOv2: Learning Robust Visual Features without Supervision", "2304.07193"],
  ["Caron et al., 2021", "Emerging Properties in Self-Supervised Vision Transformers (DINO)", "2104.14294"],
  ["Zhou et al., 2022", "iBOT: Image BERT Pre-Training with Online Tokenizer", "2111.07832"],
  ["Sablayrolles et al., 2019", "Spreading vectors for similarity search (régulariseur KoLeo)", "1806.03198"],
  ["Dosovitskiy et al., 2021", "An Image is Worth 16x16 Words (Vision Transformer)", "2010.11929"],
  ["Steiner et al., 2021", "How to train your ViT? (AugReg)", "2106.10270"],
  ["He et al., 2016", "Deep Residual Learning for Image Recognition (ResNet)", "1512.03385"],
  ["Hermans, Beyer & Leibe, 2017", "In Defense of the Triplet Loss for Person Re-Identification", "1703.07737"],
];

export function howItWorks() {
  return h("section", { class: "how" },
    h("p", { class: "section-lead" },
      "Vache ID ne classe pas les images dans une liste fixe de vaches : il apprend une ", term("métrique"), ". ",
      "Un réseau de neurones transforme chaque photo en un ", term("embedding"), " : un vecteur de 512 nombres, de norme 1. ",
      "Il est entraîné pour que deux photos de la même vache donnent des vecteurs proches, et deux vaches différentes des vecteurs éloignés. ",
      "Reconnaître une vache revient alors à chercher ses plus proches voisins dans le troupeau. C'est le principe de la ",
      term("ré-identification"), " (re-ID), le même que pour la reconnaissance faciale. Conséquence pratique : ajouter une vache ne demande aucun ré-entraînement, il suffit d'ajouter ses photos."),

    card("1 · L'architecture de l'application", "Tout tourne en local : le navigateur dialogue avec un petit serveur Python.",
      flow([
        ["Navigateur", "Pages Identifier, Troupeau, Modèles et Entraînement, en JavaScript sans build"],
        ["Serveur FastAPI", "Routes /api ; les opérations longues renvoient un flux NDJSON", "blue"],
        ["Engine PyTorch", "Charge les modèles (CPU ou GPU), cache LRU des 2 derniers utilisés", "blue"],
        ["Library", "SQLite (vaches, photos, modèles, embeddings en cache) + photos et poids .pth sur disque", "gray"],
      ]),
      more("Détails",
        p("Les opérations longues (indexation, reconnaissance, évaluation) renvoient un flux ", term("NDJSON"),
          " : une ligne JSON par événement. La page affiche donc la progression et les résultats intermédiaires au fur et à mesure, frame par frame pour une vidéo. ",
          "L'entraînement tourne en arrière-plan ; la page Entraînement interroge régulièrement son état (loss de chaque step, métriques de chaque epoch)."),
        p("L'embedding de chaque photo est calculé une seule fois par modèle puis stocké dans SQLite. Ajouter une photo ne recalcule que la sienne."))),

    card("2 · DINOv2 : ce que fait le backbone", "Le backbone est la partie pré-entraînée du réseau, qui transforme les pixels en features. DINOv2 (Meta AI, 2023) est celui recommandé.",
      h("h4", {}, "Un Vision Transformer (ViT-S/14)"),
      p("L'image 224 × 224 est découpée en une grille de 16 × 16 = ", term("256 patches"), " de 14 × 14 pixels. ",
        "Chaque patch est projeté linéairement en un vecteur de 384 dimensions (un ", term("token"), "), auquel on ajoute un ",
        term("position embedding"), " qui indique où il se trouve dans l'image. Un token spécial ", term("[CLS]"), " est ajouté à la séquence."),
      p("La séquence de 257 tokens traverse ", term("12 blocs Transformer"), ". Chaque bloc applique une ", term("self-attention"),
        " à 6 têtes, puis un petit MLP. Grâce à l'attention, chaque token peut combiner l'information de tous les autres : une tache sur le flanc est mise en relation avec la forme de la tête ou une autre tache à l'autre bout du corps, dès le premier bloc. ",
        "Un réseau convolutif comme ResNet, lui, n'élargit son champ de vision que progressivement, couche après couche."),
      p("Le réseau compte environ 21 millions de paramètres. Vache ID utilise la sortie finale du token [CLS], un vecteur de 384 nombres qui résume l'image entière."),
      math("x ∈ ℝ", sup("224×224×3"), " → 256 patches + [CLS] → 12 × (self-attention + MLP) → h", sub("[CLS]"), " ∈ ℝ", sup("384")),

      h("h4", {}, "Comment il a été pré-entraîné"),
      p(term("Les données."), " LVD-142M : 142 millions d'images, ", term("sans aucune étiquette"),
        ". Elles ont été sélectionnées automatiquement parmi environ 1,2 milliard d'images du web : suppression des doublons, puis recherche des images visuellement proches de jeux de données de référence, pour obtenir un ensemble à la fois propre et diversifié."),
      p(term("L'auto-distillation student / teacher."), " Deux réseaux de même architecture reçoivent des vues différentes de la même image. ",
        "Le ", term("student"), " est entraîné par descente de gradient. Le ", term("teacher"),
        " ne l'est pas : ses poids sont une moyenne mobile exponentielle (EMA) de ceux du student. C'est donc une version lissée et plus stable du student, qui lui sert de cible."),
      dinoDiagram(),
      list(
        [term("Multi-crop et loss DINO."), " Chaque image produit 2 crops globales (grandes) et plusieurs crops locales (petites). Le teacher ne voit que les globales ; le student voit tout. Pour chaque vue, une head transforme le token [CLS] en distribution de probabilité sur des dizaines de milliers de « prototypes » appris. Le student doit retrouver, à partir d'une petite crop locale, la distribution que le teacher a produite sur la vue globale (cross-entropy). Le réseau doit donc relier un détail local au contexte global, et rester stable face au cadrage, aux couleurs et au flou."],
        [term("iBOT (masked image modeling)."), " Une partie des patches est masquée dans l'image donnée au student. Pour chaque patch masqué, il doit prédire la sortie du teacher, qui voit l'image complète. Résultat : chaque token de patch encode finement la texture et le motif local, une information a priori utile pour décrire une robe tachetée."],
        [term("Éviter l'effondrement."), " La solution triviale serait de renvoyer le même vecteur pour toutes les images. Elle est empêchée par le centrage Sinkhorn-Knopp et la faible température du teacher, qui équilibrent et affûtent ses distributions. S'y ajoute le régulariseur ", term("KoLeo"), ", qui pousse les features d'un batch à s'étaler uniformément."],
        [term("Distillation."), " Cette recette a servi à entraîner un très grand modèle, ViT-g/14 (1,1 milliard de paramètres). Le ViT-S/14 utilisé ici est un student entraîné à imiter ce ViT-g gelé : il hérite d'une grande partie de sa qualité pour environ 50 fois moins de calcul."],
      ),
      math("L = L", sub("DINO"), "(p", sub("t"), ", p", sub("s"), ") sur [CLS] + L", sub("iBOT"), "(p", sub("t"), ", p", sub("s"),
        ") sur les patches masqués + λ · L", sub("KoLeo"), ",   avec   L", sub("DINO"), " = − Σ", sub("k"), " p", sub("t"), "(k) · log p", sub("s"), "(k)"),

      h("h4", {}, "Pourquoi c'est un bon point de départ pour les vaches"),
      p("Attention : ni DINOv2 ni les modèles ImageNet n'ont été entraînés à ", term("reconnaître des individus"),
        ". L'objectif de DINOv2 est la cohérence entre vues : deux crops augmentés de la même image doivent donner la même représentation. ",
        "Ce n'est pas un objectif d'identification. Rien ne garantit que deux photos d'une même vache, prises un autre jour sous un autre angle, seront proches, ni que deux vaches voisines seront éloignées."),
      p("En pratique, ces features auto-supervisées se révèlent souvent riches en détails de texture et de forme, car l'objectif ne les pousse pas à les écarter. ",
        "Un classifieur ImageNet, lui, n'a besoin que de séparer ses 1000 classes ; il n'a aucune raison de conserver ce qui distingue deux individus d'une même classe. ",
        "La capacité à séparer les robes est donc une propriété ", term("émergente"), ", pas apprise explicitement. C'est une hypothèse raisonnable, mais elle doit être ",
        term("vérifiée sur votre troupeau"), " avec « Évaluer sur le troupeau » (rank-1, mAP, distributions des scores)."),
      p("Le fine-tuning (carte 4) sert précisément à combler cet écart : la triplet loss transforme ces features génériques en un espace où la distance reflète l'identité de la vache. ",
        "Les métriques held-out et open-set, mesurées sur des photos et des vaches jamais vues à l'entraînement, montrent ensuite si cette adaptation améliore réellement le modèle de départ."),
      p(term("DINOv3 ViT-S/16"), " découpe la même image en 196 patches de 16 × 16 pixels. Comme DINOv2, il produit 384 features globales pour la head de Vache ID. ",
        "Comparez les deux backbones sur des photos prises lors d'une autre session avant de choisir."),
      backboneTable()),

    card("3 · Le réseau de Vache ID", "Tous les modèles ont la même structure : seuls le backbone et les poids entraînés diffèrent.",
      flow([
        ["Photo", "Redimensionnée en 224 × 224, normalisée avec les statistiques ImageNet"],
        ["Backbone", "384 features (DINOv2/v3), 2 048 (ResNet-50) ou 768 (ViT-B)", "blue"],
        ["LayerNorm + dropout", "Recentre et met à l'échelle les features ; dropout 10 % à l'entraînement"],
        ["Head linéaire", "Projection vers 512 dimensions, initialisée orthogonale", "blue"],
        ["Normalisation L2", "L'embedding est ramené sur la sphère unité", "green"],
      ]),
      math("f(x) = z / ‖z‖,   z = W · Dropout(LayerNorm(backbone(x))) + b,   W ∈ ℝ", sup("512 × D")),
      more("Détails",
        list(
          [term("Prétraitement."), " L'image est redimensionnée en 224 × 224 sans recadrage, puis chaque canal RGB est normalisé avec la moyenne et l'écart-type d'ImageNet : ce sont les statistiques que le backbone a vues pendant son pré-entraînement. Avant cela, l'orientation EXIF est corrigée et le grand côté limité à 1 280 px."],
          [term("Head orthogonale."), " W est initialisée comme une matrice orthogonale et b à zéro. Avec DINOv2 ou DINOv3 (384 → 512), ses colonnes sont orthonormées (WᵀW = I) : la projection conserve exactement les produits scalaires. Avant tout fine-tuning, la géométrie de l'embedding est donc celle des features du backbone après LayerNorm (centrées et mises à l'échelle, gain initial 1). Le fine-tuning part ainsi d'un point déjà bon au lieu d'une projection aléatoire."],
          [term("Sphère unité."), " Comme ‖f(x)‖ = 1, la similarité cosinus se réduit à un produit scalaire : s(a, b) = ⟨f(a), f(b)⟩ ∈ [−1, 1]. Elle est liée à la distance euclidienne par d(a, b) = √(2 − 2 · s(a, b)). Le threshold et les scores affichés dans l'application sont ces similarités."],
        ))),

    card("4 · Le fine-tuning", "Le fine-tuning part d'un modèle existant et en crée un nouveau ; l'original est conservé. Les étapes 2 à 4 se répètent à chaque step de chaque epoch.",
      flow([
        ["Découper le troupeau", "Photos d'entraînement, photos held-out, et vaches exclues jouant les « inconnues ». Score de départ mesuré."],
        ["Tirer un batch P × K", "P vaches × K photos, avec augmentations aléatoires", "blue"],
        ["Batch-hard triplet loss", "Le positif le plus loin doit être plus proche que le négatif le plus proche, d'au moins m", "orange"],
        ["Mettre à jour les poids", "AdamW + learning rate en cosinus, sur la partie dégelée du réseau", "blue"],
        ["Valider, garder le meilleur", "À chaque epoch : Rank-1, mAP, open-set accuracy. Meilleure epoch sauvegardée avec son threshold", "green"],
      ]),
      h("div", { class: "split" },
        tripletDiagram(),
        h("div", {},
          h("h4", {}, "La loss : batch-hard triplet"),
          p("Pour chaque image a du batch (l'", term("ancre"), "), on cherche dans le batch la photo de la même vache la plus éloignée (", term("positif difficile"),
            ") et la photo d'une autre vache la plus proche (", term("négatif difficile"), "). La loss est nulle seulement si le négatif est plus loin que le positif d'au moins la marge m (0,3 par défaut)."),
          math("L = (1/B) · Σ", sub("a"), " max(0,  max", sub("p : y(p) = y(a)"), " d(a, p) − min", sub("n : y(n) ≠ y(a)"), " d(a, n) + m)"),
          p("Ne garder que les cas les plus difficiles concentre l'apprentissage sur les confusions réelles, par exemple deux vaches aux robes très semblables. Les triplets déjà faciles ne contribuent plus."))),
      more("Détails",
        list(
          [term("Découpage."), " 20 % des vaches sont exclues entièrement : elles jouent les vaches inconnues. Pour chaque autre vache, 25 % des photos sont mises de côté (held-out), en gardant toujours au moins 2 photos pour l'entraînement. Le tirage est fixé par une seed, donc reproductible."],
          [term("Batch P × K."), " Par défaut 6 vaches × 4 photos = 24 images. Cet échantillonnage garantit que chaque ancre a des positifs et des négatifs dans le même batch."],
          [term("Augmentations."), " Recadrage aléatoire de 55 à 100 % d'une image 252 px, ramené à 224 px, rotation de ±8°, image parfois réduite puis agrandie (basse résolution, comme une vidéo réencodée ou une vache lointaine), variation de luminosité et de contraste (±40 %), de saturation (±30 %) et de teinte, parfois en noir et blanc, et effacement aléatoire d'un rectangle (2 à 20 % de l'image, une fois sur deux) pour simuler une barrière ou une autre vache. Le but : que le réseau ne s'appuie pas sur ce qu'une vidéo partage en plus de la vache (cadrage, lumière, cornadis). Pas de miroir horizontal : une robe en miroir est un motif que la vache n'a pas."],
          [term("Partie entraînée."), " « Head uniquement » : LayerNorm + head linéaire. « Derniers blocs » (par défaut) : en plus, les 2 derniers blocs Transformer et la norme finale, ou le dernier étage (layer4) pour ResNet. « Réseau complet » : tout. Le reste est gelé. Les couches BatchNorm de ResNet restent figées, car des batchs aussi petits fausseraient leurs statistiques."],
          [term("Optimisation."), " AdamW, learning rate 1e-4 par défaut, weight decay 1e-4, décroissance en cosinus sur l'ensemble des steps. Le nombre de steps par epoch est ⌈N_train / (P × K)⌉."],
          [term("Validation et sélection."), " À chaque epoch, les photos d'entraînement forment la galerie et les photos held-out servent de requêtes, ce qui donne le Rank-1 et le mAP. Les vaches inconnues servent à calibrer le threshold et à mesurer l'open-set accuracy. L'epoch retenue est celle qui maximise l'open-set accuracy, puis le mAP en cas d'égalité. Si le fine-tuning n'améliore rien, c'est visible tout de suite face au score de départ."],
          [term("Threshold calibré."), " Le plus petit τ tel qu'au plus 5 % des vaches inconnues obtiennent un score ≥ τ."],
        ),
        math("open-set accuracy = (vaches connues nommées correctement + vaches inconnues rejetées) / nombre total de requêtes"))),

    card("5 · La prédiction", "Dans Identifier, pour une photo ou pour chaque frame échantillonnée d'une vidéo.",
      flow([
        ["Indexer le troupeau", "Embedding de chaque photo du troupeau, calculé une fois et mis en cache par modèle"],
        ["Repérer les vaches", "Faster R-CNN encadre chaque vache de la photo, ou d'environ une frame par seconde d'une vidéo (20 au plus)"],
        ["Embedding de chaque vache", "Calculé sur le cadre de la vache ; en vidéo, chaque vache est suivie d'une frame à l'autre", "blue"],
        ["Similarités", "Produit scalaire avec chaque photo du troupeau ; une photo identique à la requête est exclue"],
        ["Meilleure photo par vache", "Score d'une vache = sa photo la plus proche ; 5 meilleures vaches affichées", "blue"],
        ["Threshold et marge", "Score ≥ τ et avance ≥ marge sur la deuxième : c'est cette vache. Avance trop faible : incertaine. Sinon : vache inconnue", "green"],
      ]),
      math("score(c) = max", sub("j ∈ photos de c"), " ⟨q, g", sub("j"), "⟩.   Décision : argmax", sub("c"), " score(c) si max", sub("c"), " score(c) ≥ τ, sinon « inconnue »."),
      more("Détails",
        list(
          [term("Détection."), " Un Faster R-CNN (MobileNetV3, pré-entraîné sur COCO, environ 74 Mo téléchargés au premier usage) propose des cadres. COCO confond souvent une vache vue de dessus ou de très près avec un autre animal : toutes les classes d'animaux sont donc acceptées comme « vache », puis les cadres qui se chevauchent ou sont contenus dans un plus grand sont supprimés (10 vaches au plus par image). Si aucune vache n'est trouvée, l'image entière est utilisée. Les photos du troupeau sont recadrées de la même façon (un cadre par photo, la plus grande vache), pour que requête et galerie se ressemblent."],
          [term("Suivi."), " D'une frame à l'autre, chaque cadre continue une piste si son embedding ressemble à celui de la piste (score ≥ threshold du modèle), ou si son IoU avec le cadre de la piste à la frame précédente est ≥ 0,3 (après un trou, la caméra a pu bouger : le cadre ne prouve plus rien) sans que l'apparence le contredise (score ≥ threshold − 0,3). Revue à la frame suivante, une vache ressemble à sa vue précédente à peu près autant que d'habitude : un score inférieur de plus de 0,05 à la médiane des scores frame à frame de la piste signale une autre vache venue à sa place (caméra qui longe le cornadis, cadre couvrant toute l'image). Sinon, une nouvelle vache est ouverte : couper une vache en deux pistes est sans conséquence, alors que mélanger deux vaches fausserait les deux identités. Une piste disparue plus de 2 frames n'est plus prolongée."],
          [term("Vues médiocres."), " Une vue est mise de côté si la vache est coupée dans un coin de l'image (cadre touchant deux bords adjacents et couvrant moins de 40 % de l'image), si elle couvre moins de 5 % de l'image ou si le détecteur est peu sûr (score < 0,6). Elle reste suivie mais ne compte pas dans l'embedding de la vache, sauf si la vache n'a aucune bonne vue."],
          [term("Vues ajoutées au troupeau."), " Une bonne vue ne rejoint le troupeau que si son pelage peut s'apprendre : au moins 96 pixels de côté, pas trop sombre (90e centile des gris ≥ 60), nette (variance du Laplacien ≥ 30 à 224 pixels) et sans autre vache couvrant la moitié du cadre (derrière le cornadis, la voisine serait apprise aussi)."],
          [term("Marge."), " La vache la plus proche n'est nommée que si elle devance la deuxième d'au moins la marge (0,05 par défaut) ; sinon la réponse est « incertaine ». Sur les photos du troupeau, toutes les mauvaises réponses avaient une avance de 0,036 au plus."],
          [term("Vidéo."), " Chaque frame donne son propre embedding e_i pour chaque vache suivie. L'embedding de la vache est leur moyenne, renormalisée : e_vache = Σ e_i / ‖Σ e_i‖. Moyenner atténue le bruit d'une frame isolée (angle défavorable, flou, occlusion), si bien que la décision se stabilise au fil des frames."],
          [term("Doublons."), " Si la requête est exactement une photo déjà présente dans le troupeau (même empreinte SHA-256 des pixels), cette photo est exclue. Sinon, le test serait trivialement réussi avec un score de 1."],
          [term("Plus proche voisin par vache."), " On prend le maximum plutôt que la moyenne des photos d'une vache : il suffit qu'une seule photo du troupeau ressemble à la requête (même côté, même posture). Ajouter des photos variées de chaque vache améliore donc directement la reconnaissance."],
          [term("Carte 2D."), " La carte affiche les embeddings du troupeau projetés sur leurs 2 premières composantes principales (ACP par SVD), avec la requête projetée dans le même plan. C'est une vue approximative : 2 axes ne résument qu'une partie des 512 dimensions, et deux points proches sur la carte ne sont pas forcément proches en réalité."],
        ))),

    card("Références", "Les articles d'origine des méthodes utilisées.",
      h("ol", { class: "references" }, REFERENCES.map(([authors, title, arxiv]) => h("li", {},
        `${authors} — `, h("a", { href: `https://arxiv.org/abs/${arxiv}`, target: "_blank", rel: "noopener" }, title), ` (arXiv:${arxiv})`)))),
  );
}
