import unittest

import torch

from knowledge_distillation import (
    DistillationConfig,
    FixedShiftDataset,
    MLP,
    MNIST_BACKGROUND,
    RandomShiftDataset,
    distillation_loss,
    shift_image,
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

    def test_shift_uses_normalized_black_and_does_not_wrap(self) -> None:
        image = torch.full((1, 4, 4), MNIST_BACKGROUND)
        image[0, 0, 0] = 1.0
        shifted = shift_image(image, dy=1, dx=1)
        self.assertEqual(shifted[0, 1, 1].item(), 1.0)
        self.assertAlmostEqual(shifted[0, 0, 0].item(), MNIST_BACKGROUND)
        self.assertAlmostEqual(shifted[0, 3, 3].item(), MNIST_BACKGROUND)

    def test_fixed_shift_dataset_is_deterministic(self) -> None:
        image = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)
        dataset = FixedShiftDataset([(image, torch.tensor(3))], dy=0, dx=-1)
        first, first_label = dataset[0]
        second, second_label = dataset[0]
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(first_label.item(), second_label.item())


if __name__ == "__main__":
    unittest.main()
