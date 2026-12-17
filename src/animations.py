
# -*- coding: utf-8 -*-

"""
Trois scènes Manim :
- RNNScene : propagation d'une séquence dans un RNN.
- LSTMScene : rôle des portes et de la mémoire d'un LSTM.
- CNNPipelineScene : passage d'une image dans le pipeline multi-chiffres.
"""

from pathlib import Path
import numpy as np
from manim import *


class RNNScene(Scene):
    def construct(self):

        title = Text("Fonctionnement d'un RNN", font_size=34)
        title.to_edge(UP, buff=0.35)

        subtitle = Text(
            "Une séquence est traitée étape par étape",
            font_size=21
        )
        subtitle.next_to(title, DOWN, buff=0.12)

        self.play(Write(title), FadeIn(subtitle))
        self.wait(1)
        self.play(FadeOut(subtitle))

        inputs = VGroup(*[
            RoundedRectangle(width=1.0, height=0.65, corner_radius=0.12)
            for _ in range(3)
        ]).arrange(RIGHT, buff=1.45).move_to(DOWN * 2.0)

        labels = VGroup(*[
            Text(f"x{i}", font_size=25).move_to(box)
            for i, box in enumerate(inputs, start=1)
        ])

        hidden = VGroup(*[
            Circle(radius=0.42)
            for _ in range(3)
        ]).arrange(RIGHT, buff=1.55).move_to(ORIGIN)

        hlabels = VGroup(*[
            Text(f"h{i}", font_size=24).move_to(circle)
            for i, circle in enumerate(hidden, start=1)
        ])

        outputs = VGroup(*[
            RoundedRectangle(width=0.9, height=0.55, corner_radius=0.1)
            for _ in range(3)
        ]).arrange(RIGHT, buff=1.4).move_to(UP * 1.65)

        olabels = VGroup(*[
            Text(f"y{i}", font_size=22).move_to(box)
            for i, box in enumerate(outputs, start=1)
        ])

        self.play(
            LaggedStart(*[Create(x) for x in inputs], lag_ratio=0.2),
            FadeIn(labels)
        )

        self.play(
            LaggedStart(*[Create(x) for x in hidden], lag_ratio=0.2),
            FadeIn(hlabels)
        )

        self.play(
            LaggedStart(*[Create(x) for x in outputs], lag_ratio=0.2),
            FadeIn(olabels)
        )

        arrows = VGroup()

        for i in range(3):
            arrows.add(
                Arrow(inputs[i].get_top(), hidden[i].get_bottom(), buff=0.08)
            )

            arrows.add(
                Arrow(hidden[i].get_top(), outputs[i].get_bottom(), buff=0.08)
            )

            if i < 2:
                arrows.add(
                    Arrow(
                        hidden[i].get_right(),
                        hidden[i + 1].get_left(),
                        buff=0.08
                    )
                )

        self.play(Create(arrows), run_time=2)

        note = Text(
            "L'état caché transmet une information\nà l'étape suivante.",
            font_size=22,
            line_spacing=0.8
        ).to_edge(DOWN, buff=0.3)

        self.play(FadeIn(note))

        for i in range(3):
            self.play(
                Indicate(hidden[i], color=YELLOW),
                Indicate(inputs[i], color=GREEN),
                run_time=0.8
            )

        self.wait(2)


class LSTMScene(Scene):
    def construct(self):

        title = Text("Fonctionnement d'un LSTM", font_size=34)
        title.to_edge(UP, buff=0.35)

        subtitle = Text(
            "Le LSTM contrôle les informations à mémoriser",
            font_size=21
        )
        subtitle.next_to(title, DOWN, buff=0.12)

        self.play(Write(title), FadeIn(subtitle))
        self.wait(1)
        self.play(FadeOut(subtitle))

        memory = RoundedRectangle(
            width=11.5,
            height=0.9,
            corner_radius=0.15
        ).move_to(UP * 1.55)

        memory_label = Text(
            "État de la cellule : mémoire à long terme",
            font_size=23
        ).move_to(memory)

        self.play(Create(memory), Write(memory_label))

        gate_names = [
            "Porte d'oubli\nQue faut-il\noublier ?",
            "Porte d'entrée\nQuelle information\ngarder ?",
            "Porte de sortie\nQue transmettre ?"
        ]

        gates = VGroup(*[
            RoundedRectangle(
                width=3.1,
                height=1.45,
                corner_radius=0.15
            )
            for _ in range(3)
        ]).arrange(RIGHT, buff=0.35).move_to(DOWN * 0.2)

        gate_labels = VGroup(*[
            Text(
                name,
                font_size=15,
                line_spacing=0.8
            ).move_to(gate)
            for name, gate in zip(gate_names, gates)
        ])

        self.play(
            LaggedStart(*[Create(g) for g in gates], lag_ratio=0.2),
            FadeIn(gate_labels)
        )

        arrows = VGroup(*[
            Arrow(
                gate.get_top(),
                memory.get_bottom(),
                buff=0.08
            )
            for gate in gates
        ])

        self.play(Create(arrows), run_time=2)

        explanation = Text(
            "Les portes filtrent et mettent à jour\n"
            "les informations de la séquence.",
            font_size=21,
            line_spacing=0.8
        ).to_edge(DOWN, buff=0.35)

        self.play(FadeIn(explanation))

        for gate in gates:
            self.play(
                Indicate(gate, color=YELLOW),
                run_time=0.9
            )

        self.wait(3)


class CNNPipelineScene(Scene):
    def construct(self):

        title = Text(
            "Lecture d'un nombre avec un CNN",
            font_size=32
        ).to_edge(UP, buff=0.3)

        self.play(Write(title))
        self.wait(1)

        root = Path(__file__).resolve().parents[1]
        image_path = root / "outputs" / "sample_multidigit.png"

        if image_path.exists():
            original = ImageMobject(str(image_path))
            original.width = 3.7

            original_label = Text(
                "Image d'entrée",
                font_size=20
            )

            original_group = VGroup(
                original,
                original_label
            ).arrange(DOWN, buff=0.2)

            original_group.move_to(LEFT * 4.7)

            self.play(FadeIn(original_group))

        else:
            original_group = Text(
                "Exécuter d'abord cnn_mnist.py\n"
                "pour créer sample_multidigit.png",
                font_size=19
            ).move_to(LEFT * 4.5)

            self.play(FadeIn(original_group))

        steps = [
            ("1. Localisation", "Repérer les zones contenant des chiffres"),
            ("2. Segmentation", "Séparer les chiffres de gauche à droite"),
            ("3. Filtres CNN", "Détecter les traits et les formes"),
            ("4. Feature maps", "Construire des caractéristiques"),
            ("5. Probabilités", "Choisir une classe entre 0 et 9")
        ]

        previous = None

        for heading, description in steps:

            card = RoundedRectangle(
                width=6.0,
                height=0.72,
                corner_radius=0.12
            )

            label = Text(
                heading,
                font_size=20
            )

            detail = Text(
                description,
                font_size=15
            )

            label.move_to(card.get_center() + UP * 0.13)
            detail.move_to(card.get_center() + DOWN * 0.15)

            group = VGroup(card, label, detail)

            if previous is None:
                group.move_to(RIGHT * 2.0 + UP * 1.45)
            else:
                group.next_to(previous, DOWN, buff=0.16)

            self.play(FadeIn(group), run_time=1.0)
            self.wait(5)

            previous = group

        conclusion = Text(
            "Le nombre final est la suite des chiffres prédits.",
            font_size=20
        ).to_edge(DOWN, buff=0.25)

        self.play(Write(conclusion))
        self.wait(3)
