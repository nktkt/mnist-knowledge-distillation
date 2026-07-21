import unittest

import torch

from knowledge_distillation import (
    DistillationConfig,
    MLP,
    RandomShiftDataset,
    distillation_loss,
)


class DistillationTests(unittest.TestCase):
    def test_model_output_shape(self) -> None:
        model = MLP((32, 16))
        output = model(torch.randn(5, 1, 28, 28))
        self.assertEqual(output.shape, (5, 10))

    def test_distillation_loss_backpropagates_only_to_student(self) -> None:
        student_logits = torch.randn(8, 10, requires_grad=True)
        teacher_logits = torch.randn(8, 10, requires_grad=True)
        labels = torch.randint(0, 10, (8,))

        total, soft, hard = distillation_loss(
            student_logits,
            teacher_logits.detach(),
            labels,
            DistillationConfig(temperature=4.0, alpha=0.9),
        )
        total.backward()

        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(soft))
        self.assertTrue(torch.isfinite(hard))
        self.assertIsNotNone(student_logits.grad)
        self.assertIsNone(teacher_logits.grad)

    def test_identical_distributions_have_near_zero_soft_loss(self) -> None:
        logits = torch.randn(8, 10)
        labels = torch.randint(0, 10, (8,))
        _, soft, _ = distillation_loss(
            logits.clone().requires_grad_(),
            logits,
            labels,
            DistillationConfig(temperature=3.0, alpha=1.0),
        )
        self.assertAlmostEqual(soft.item(), 0.0, places=5)

    def test_random_shift_preserves_shape_and_label(self) -> None:
        image = torch.ones(1, 28, 28)
        dataset = [(image, torch.tensor(7))]
        shifted, label = RandomShiftDataset(dataset, max_shift=2)[0]
        self.assertEqual(shifted.shape, image.shape)
        self.assertEqual(label.item(), 7)
        self.assertLessEqual(shifted.sum().item(), image.sum().item())


if __name__ == "__main__":
    unittest.main()
