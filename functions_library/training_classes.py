import torch
import torch.nn.functional as F

class _GaussianNLLBase(torch.nn.Module):
    def __init__(
        self,
        reduction: str,
        min_log_variance: float,
        max_log_variance: float,
    ):
        super().__init__()
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(
                "reduction must be 'none', 'mean', or 'sum'."
            )
        if min_log_variance >= max_log_variance:
            raise ValueError(
                "min_log_variance must be smaller than max_log_variance."
            )
        self.reduction = reduction
        self.min_log_variance = min_log_variance
        self.max_log_variance = max_log_variance

    def _split_outputs(
        self,
        outputs: torch.Tensor,
        targets: torch.Tensor,
        loss_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if outputs.ndim == 0 or outputs.shape[-1] == 0:
            raise ValueError(f"{loss_name} expects a non-empty output tensor.")

        target_values = (
            targets.reshape(targets.shape[0], -1)
            if targets.ndim > 1
            else targets
        )

        if outputs.shape[-1] == 2:
            mean = outputs[..., 0]
            raw_log_variance = outputs[..., 1]
        elif (
            outputs.shape[-1] % 2 == 0
            and target_values.ndim == 2
            and target_values.shape[-1] == outputs.shape[-1] // 2
        ):
            mean = outputs[..., 0::2]
            raw_log_variance = outputs[..., 1::2]
        else:
            raise ValueError(
                f"{loss_name} expects output_size=2 for scalar targets or "
                "an even output_size with one mean/log-variance pair per "
                "target value."
            )

        try:
            target_values = target_values.reshape_as(mean)
        except RuntimeError as error:
            raise ValueError(
                f"{loss_name} received targets with shape {tuple(targets.shape)} "
                f"that is incompatible with outputs of shape {tuple(outputs.shape)}."
            ) from error

        return mean, raw_log_variance, target_values

    def _bounded_log_variance(self, raw_log_variance: torch.Tensor) -> torch.Tensor:
        # Softplus keeps the lower variance bound differentiable while the
        # upper bound prevents overflow in exp(-log_variance).
        log_variance = self.min_log_variance + F.softplus(
            raw_log_variance - self.min_log_variance
        )
        return log_variance.clamp(max=self.max_log_variance)

    def _reduce(self, losses: torch.Tensor) -> torch.Tensor:
        if self.reduction == "mean":
            return losses.mean()
        if self.reduction == "sum":
            return losses.sum()
        return losses


class AngularMSELoss(torch.nn.Module):
    def __init__(self, reduction: str = "mean"):
        super().__init__()
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(
                "reduction must be 'none', 'mean', or 'sum'."
            )
        self.reduction = reduction

    def forward(
        self,
        outputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes mean squared error for periodic angular values.

        Angles are expected in radians. Differences are wrapped to the
        interval ``[-pi, pi]``, making ``-pi`` and ``pi`` equivalent.

        Arguments:
            outputs: Predicted angles.
            targets: Target angles.

        Returns:
            The squared wrapped angular residual, reduced according to
            ``reduction``.

        ``reduction`` controls whether the result is returned elementwise or
        reduced by mean or sum.
        """
        residual = torch.atan2(
            torch.sin(outputs - targets),
            torch.cos(outputs - targets),
        )
        return F.mse_loss(
            residual,
            torch.zeros_like(residual),
            reduction=self.reduction,
        )


class GaussianNLLLoss(_GaussianNLLBase):
    def __init__(
        self,
        reduction: str = "mean",
        min_log_variance: float = -10.0,
        max_log_variance: float = 7.0,
    ):
        super().__init__(reduction, min_log_variance, max_log_variance)

    def forward(
        self,
        outputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes the Gaussian negative log-likelihood loss.

        Arguments:
            outputs: A tensor whose final dimension contains alternating mean and
                raw log-variance values. Scalar targets use ``[mean, logvar]``;
                multiple targets use one such pair per target.
            targets: A tensor with one target value for each predicted mean.

        Returns:
            A scalar for ``mean`` or ``sum`` reduction, otherwise the
            elementwise loss tensor.
        """
        mean, raw_log_variance, targets = self._split_outputs(
            outputs, targets, "GaussianNLLLoss"
        )
        log_variance = self._bounded_log_variance(raw_log_variance)
        squared_error = (targets - mean).square()

        losses = 0.5 * (
            torch.exp(-log_variance) * squared_error
            + log_variance
        )
        return self._reduce(losses)


class GaussianVarianceNLLLoss(_GaussianNLLBase):
    def __init__(
        self,
        reduction: str = "mean",
        min_log_variance: float = -10.0,
        max_log_variance: float = 7.0,
    ):
        super().__init__(reduction, min_log_variance, max_log_variance)

    def forward(
        self,
        outputs: torch.Tensor,
        targets: torch.Tensor,
        value_outputs: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute Gaussian negative log-likelihood for fixed value predictions.

        ``outputs`` contains only the variance model's raw log-variance
        predictions. ``value_outputs`` contains predictions from the already
        trained value model and is detached before calculating the residual,
        so gradients from this loss update only the variance model.

        Arguments:
            outputs: Raw log-variance predictions.
            targets: Target values, reshaped to match ``outputs``.
            value_outputs: Fixed value predictions, reshaped to match
                ``outputs``.

        Returns:
            The loss reduced according to ``reduction``.
        """
        if outputs.ndim == 0:
            raise ValueError(
                "GaussianVarianceNLLLoss expects a non-scalar output tensor."
            )

        try:
            targets = targets.reshape_as(outputs)
        except RuntimeError as error:
            raise ValueError(
                "GaussianVarianceNLLLoss received targets with shape "
                f"{tuple(targets.shape)} that is incompatible with outputs "
                f"of shape {tuple(outputs.shape)}."
            ) from error

        try:
            value_outputs = value_outputs.reshape_as(outputs)
        except RuntimeError as error:
            raise ValueError(
                "GaussianVarianceNLLLoss received value outputs with shape "
                f"{tuple(value_outputs.shape)} that is incompatible with "
                f"variance outputs of shape {tuple(outputs.shape)}."
            ) from error

        log_variance = self._bounded_log_variance(outputs)
        squared_error = (targets - value_outputs.detach()).square()
        losses = 0.5 * (
            torch.exp(-log_variance) * squared_error
            + log_variance
        )
        return self._reduce(losses)


class RobustGaussianVarianceNLLLoss(_GaussianNLLBase):
    def __init__(
        self,
        reduction: str = "mean",
        min_log_variance: float = -10.0,
        max_log_variance: float = 10.0,
        degrees_of_freedom: float = 4.0,
    ):
        super().__init__(reduction, min_log_variance, max_log_variance)
        if degrees_of_freedom <= 2.0:
            raise ValueError(
                "degrees_of_freedom must be greater than 2 so the variance "
                "is finite."
            )
        self.degrees_of_freedom = degrees_of_freedom

    def forward(
        self,
        outputs: torch.Tensor,
        targets: torch.Tensor,
        value_outputs: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute a Student-t-style loss for fixed value predictions.

        Unlike Gaussian NLL, the residual term grows logarithmically for large
        standardized residuals instead of squaring them. This makes it better
        suited to targets with long tails and extreme outliers. The
        parameter-independent normalization terms are omitted. ``outputs``
        contains the variance model's raw log-variance predictions. The
        variance is bounded before use, and ``degrees_of_freedom`` must exceed
        two.

        Arguments:
            outputs: Raw log-variance predictions.
            targets: Target values, reshaped to match ``outputs``.
            value_outputs: Fixed value predictions, reshaped to match
                ``outputs``.

        Returns:
            The loss reduced according to ``reduction``.
        """
        if outputs.ndim == 0:
            raise ValueError(
                "RobustGaussianVarianceNLLLoss expects a non-scalar output "
                "tensor."
            )

        try:
            targets = targets.reshape_as(outputs)
        except RuntimeError as error:
            raise ValueError(
                "RobustGaussianVarianceNLLLoss received targets with shape "
                f"{tuple(targets.shape)} that is incompatible with outputs "
                f"of shape {tuple(outputs.shape)}."
            ) from error

        try:
            value_outputs = value_outputs.reshape_as(outputs)
        except RuntimeError as error:
            raise ValueError(
                "RobustGaussianVarianceNLLLoss received value outputs with "
                f"shape {tuple(value_outputs.shape)} that is incompatible "
                f"with variance outputs of shape {tuple(outputs.shape)}."
            ) from error

        log_variance = self._bounded_log_variance(outputs)
        variance = torch.exp(log_variance)
        residual = targets - value_outputs.detach()
        nu = torch.as_tensor(
            self.degrees_of_freedom,
            device=residual.device,
            dtype=residual.dtype,
        )

        losses = (
            0.5 * log_variance
            + 0.5 * (nu + 1.0)
            * torch.log1p(residual.square() / (nu * variance))
        )
        return self._reduce(losses)


class AngularGaussianVarianceNLLLoss(_GaussianNLLBase):
    def __init__(
        self,
        reduction: str = "mean",
        min_log_variance: float = -10.0,
        max_log_variance: float = 10.0,
    ):
        super().__init__(reduction, min_log_variance, max_log_variance)

    def forward(
        self,
        outputs: torch.Tensor,
        targets: torch.Tensor,
        value_outputs: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute angular Gaussian NLL for fixed value predictions.

        ``outputs`` contains only the variance model's raw log-variance
        predictions. ``value_outputs`` contains predictions from the already
        trained value model and is detached before calculating the wrapped
        angular residual, so gradients from this loss update only the variance
        model. Angles are measured in radians.

        Arguments:
            outputs: Raw log-variance predictions.
            targets: Target angles, reshaped to match ``outputs``.
            value_outputs: Fixed predicted angles, reshaped to match
                ``outputs``.

        Returns:
            The loss reduced according to ``reduction``.
        """
        if outputs.ndim == 0:
            raise ValueError(
                "AngularGaussianVarianceNLLLoss expects a non-scalar output "
                "tensor."
            )

        try:
            targets = targets.reshape_as(outputs)
        except RuntimeError as error:
            raise ValueError(
                "AngularGaussianVarianceNLLLoss received targets with shape "
                f"{tuple(targets.shape)} that is incompatible with outputs "
                f"of shape {tuple(outputs.shape)}."
            ) from error

        try:
            value_outputs = value_outputs.reshape_as(outputs)
        except RuntimeError as error:
            raise ValueError(
                "AngularGaussianVarianceNLLLoss received value outputs with "
                f"shape {tuple(value_outputs.shape)} that is incompatible "
                f"with variance outputs of shape {tuple(outputs.shape)}."
            ) from error

        residual = torch.atan2(
            torch.sin(value_outputs.detach() - targets),
            torch.cos(value_outputs.detach() - targets),
        )
        log_variance = self._bounded_log_variance(outputs)
        losses = 0.5 * (
            torch.exp(-log_variance) * residual.square()
            + log_variance
        )
        return self._reduce(losses)


class AngularGaussianNLLLoss(_GaussianNLLBase):
    def __init__(
        self,
        reduction: str = "mean",
        min_log_variance: float = -10.0,
        max_log_variance: float = 10.0,
    ):
        super().__init__(reduction, min_log_variance, max_log_variance)

    def forward(
        self,
        outputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute Gaussian NLL using wrapped angular residuals.

        ``outputs`` contains alternating mean and raw log-variance values,
        following the layout accepted by ``GaussianNLLLoss``. Angles are
        measured in radians.

        Arguments:
            outputs: Predicted means and raw log variances.
            targets: Target angles.

        Returns:
            The loss reduced according to ``reduction``.
        """
        mean, raw_log_variance, targets = self._split_outputs(
            outputs, targets, "AngularGaussianNLLLoss"
        )
        log_variance = self._bounded_log_variance(raw_log_variance)
        residual = torch.atan2(
            torch.sin(mean - targets),
            torch.cos(mean - targets),
        )
        losses = 0.5 * (
            torch.exp(-log_variance) * residual.square()
            + log_variance
        )
        return self._reduce(losses)

class LogCoshLoss(torch.nn.Module):
    def __init__(self, reduction: str = "mean"):
        super().__init__()
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(
                "reduction must be 'none', 'mean', or 'sum'."
            )
        self.reduction = reduction

    def forward(
        self,
        outputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes the log-cosh loss.

        Arguments:
            outputs: A tensor of predicted values.
            targets: A tensor of true target values.

        Returns:
            A scalar for ``mean`` or ``sum`` reduction, otherwise the
            elementwise loss tensor.
        """
        try:
            targets = targets.reshape_as(outputs)
        except RuntimeError as error:
            raise ValueError(
                "LogCoshLoss received targets with shape "
                f"{tuple(targets.shape)} that is incompatible with outputs "
                f"of shape {tuple(outputs.shape)}."
            ) from error


        #scale = torch.clamp(targets, min=1.0)
        residual = (outputs - targets).abs()
        #res_ratio = residual / scale
        losses = (
            residual
            + F.softplus(-2.0 * residual)
            - torch.log(torch.tensor(2.0, device=outputs.device))
        )

        if self.reduction == "mean":
            return losses.mean()
        elif self.reduction == "sum":
            return losses.sum()
        return losses