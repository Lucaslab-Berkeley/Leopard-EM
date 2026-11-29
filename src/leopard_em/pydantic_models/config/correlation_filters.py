"""Set of classes for configuring correlation filters in 2DTM."""

import inspect
from typing import Annotated, Any

import torch
from pydantic import Field
from torch_fourier_filter.bandpass import bandpass_filter
from torch_fourier_filter.dft_utils import fftfreq_grid
from torch_fourier_filter.phase_randomize import phase_randomize
from torch_fourier_filter.utils import curve_1dim_to_ndim
from torch_fourier_filter.whitening import whitening_filter

from leopard_em.pydantic_models.custom_types import BaseModel2DTM

# torch-fourier-filter >= 0.7 needs the real-space shape of an rfft input, since real
# widths 2k and 2k + 1 both give k + 1 columns. Older releases have no 'image_shape'
# argument and always assume an even width.
_WHITENING_TAKES_IMAGE_SHAPE = (
    "image_shape" in inspect.signature(whitening_filter).parameters
)


def _edge_taper_window(
    image_shape: tuple[int, int], edge_taper: float, device: torch.device
) -> torch.Tensor:
    """Separable cosine roll-off (a Tukey window), 1 in the interior.

    It falls to 0 over the outer ``edge_taper`` of each axis at each end.
    """
    axes = []
    for n in image_shape:
        w = torch.ones(n, dtype=torch.float32, device=device)
        width = round(edge_taper * n)
        if width > 0:
            t = (torch.arange(width, dtype=torch.float32, device=device) + 0.5) / width
            ramp = 0.5 * (1.0 - torch.cos(torch.pi * t))
            w[:width] = ramp
            w[n - width :] = torch.minimum(w[n - width :], ramp.flip(0))
        axes.append(w)
    return axes[0][:, None] * axes[1][None, :]


def _edge_tapered_rfft(
    ref_img_rfft: torch.Tensor, image_shape: tuple[int, int], edge_taper: float
) -> torch.Tensor:
    """The RFFT of the reference image after a cosine roll-off at its edges.

    The DFT treats the image as periodic, so a step between opposite edges (an
    intensity gradient, or a feature such as a lamella edge cut by the frame) adds a
    streak along the ``kx = 0`` and ``ky = 0`` axes whose power falls off only as
    ``1 / k^2``. It can dominate the lowest bins of the radially averaged spectrum and
    make the whitening there too strong. The mean-subtracted image is rolled off to
    zero at its edges and rescaled by the window's RMS, so a stationary image keeps its
    spectrum.
    """
    # pylint: disable=not-callable
    image = torch.fft.irfftn(ref_img_rfft, s=image_shape, dim=(-2, -1))
    image = image - image.mean(dim=(-2, -1), keepdim=True)
    window = _edge_taper_window(image_shape, edge_taper, image.device)
    image = image * (window / window.square().mean().sqrt())
    tapered = torch.fft.rfftn(image, dim=(-2, -1))
    tapered[..., 0, 0] = 0.0
    return tapered


class WhiteningFilterConfig(BaseModel2DTM):
    """Configuration for the whitening filter.

    Attributes
    ----------
    enabled : bool
        If True, apply a whitening filter to the input image and template projections.
        Default is True.
    num_freq_bins : Optional[int]
        Number of frequency bins (in 1D) to use when calculating the power spectrum.
        Default is None which automatically determines the number of bins based on the
        input image size.
    max_freq : Optional[float]
        Maximum frequency, in terms of Nyquist frequency, to use when calculating the
        whitening filter. Default is 0.5 with values pixels above 0.5 being set to 1.0
        in the filter (i.e. no frequency scaling).
    do_power_spectrum : Optional[bool]
        If True, calculate the power spectral density from the power of the
        input image. Default is True. If False, then the power spectral density is
        calculated from the amplitude of the input image.
    edge_taper : float
        Roll the reference image off to zero over this fraction of each axis at each
        edge (a cosine taper) before measuring its spectrum, so that a step between
        opposite edges does not inflate the lowest frequency bins. Only the spectrum
        is measured on the tapered image; the filter applies to the image as it is.
        Default is 0.05; 0 measures the untapered image.

    Methods
    -------
    calculate_whitening_filter(ref_img_rfft, output_shape, ..., image_shape)
        Helper function for the whitening filter based on the input reference image and
        held configuration parameters.
    """

    enabled: bool = True
    num_freq_bins: int | None = None
    max_freq: float | None = 0.5  # in terms of Nyquist frequency
    do_power_spectrum: bool | None = True
    edge_taper: float = Field(default=0.05, ge=0.0, le=0.5)

    def calculate_whitening_filter(
        self,
        ref_img_rfft: torch.Tensor,
        output_shape: tuple[int, ...] | None = None,
        output_rfft: bool = True,
        output_fftshift: bool = False,
        image_shape: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        """Helper function for the whitening filter based on the input reference image.

        NOTE: This function is a wrapper around the `whitening_filter` function from
        the `torch_fourier_filter` package. It expects the input image to be RFFT'd
        and unshifted (zero-frequency component at the top-left corner). The output
        can be of any shape, but the default is to return a filer of the same input
        shape.

        Parameters
        ----------
        ref_img_rfft : torch.Tensor
            The reference image (RFFT'd and unshifted) to calculate the whitening
            filter from.
        output_shape : Optional[tuple[int, ...]]
            Desired output shape of the whitening filter. This is the filter shape in
            Fourier space *not* real space (like in the torch_fourier_filter package).
            Default is None, which is the same as the input shape.
        output_rfft : Optional[bool]
            If True, filter corresponds to a Fourier transform using the RFFT.
            Default is None, which is the same as the 'rfft' parameter.
        output_fftshift : Optional[bool]
            If True, filter corresponds to a Fourier transform followed
            by an fftshift. Default is None, which is the same as the 'fftshift'
            parameter.
        image_shape : Optional[tuple[int, ...]]
            Real-space shape of the reference image along its last two dimensions.
            Needed for odd widths, since an RFFT does not tell if the real-space width
            was even or odd. Also used as the real-space shape of the output when the
            output has the same Fourier-space shape as the reference. Default is None,
            which assumes an even width. Ignored by torch-fourier-filter releases
            before 0.7, which always assume an even width for the reference.

        Returns
        -------
        torch.Tensor
            The whitening filter with frequencies calculated from the input reference
            image.
        """
        if output_shape is None:
            output_shape = ref_img_rfft.shape

        # Handle case where whitening filter is disabled
        if not self.enabled:
            return torch.ones(output_shape, dtype=torch.float32)

        rfft_shape = tuple(ref_img_rfft.shape[-2:])
        if image_shape is None:
            image_shape = (rfft_shape[0], 2 * (rfft_shape[1] - 1))
        image_shape = tuple(int(s) for s in image_shape[-2:])
        if (image_shape[0], image_shape[1] // 2 + 1) != rfft_shape:
            raise ValueError(
                f"Real-space image shape {image_shape} does not match the reference "
                f"RFFT shape {rfft_shape}."
            )

        if self.edge_taper > 0:
            ref_img_rfft = _edge_tapered_rfft(
                ref_img_rfft, image_shape, self.edge_taper
            )

        # Convert to real-space shape for function call. Only the reference's own
        # grid has a known real-space width; otherwise assume an even width. Older
        # torch-fourier-filter releases bin the reference as if its width were even,
        # so keep the output on the same even-width frequency grid for those.
        kwargs: dict[str, Any] = {}
        output_shape = tuple(output_shape)
        if _WHITENING_TAKES_IMAGE_SHAPE:
            kwargs["image_shape"] = image_shape
        if _WHITENING_TAKES_IMAGE_SHAPE and output_shape[-2:] == rfft_shape:
            output_shape = output_shape[:-2] + image_shape
        else:
            output_shape = output_shape[:-1] + (2 * (output_shape[-1] - 1),)

        return whitening_filter(
            image_dft=ref_img_rfft,
            rfft=True,
            fftshift=False,
            dim=(-2, -1),
            num_freq_bins=self.num_freq_bins,
            max_freq=self.max_freq,
            do_power_spectrum=self.do_power_spectrum,
            output_shape=output_shape,
            output_rfft=output_rfft,
            output_fftshift=output_fftshift,
            **kwargs,
        )


class PhaseRandomizationFilterConfig(BaseModel2DTM):
    """Configuration for phase randomization filter.

    NOTE: Something is not working with the underlying torch_fourier_filter code
    for phase randomization.

    Attributes
    ----------
    enabled : bool
        If True, apply a phase randomization filter to the input image. Default
        is False.
    cuton : float
        Spatial resolution, in terms of Nyquist, above which to randomize the phase.

    Methods
    -------
    calculate_phase_randomization_filter(ref_img_rfft)
        Helper function for the phase randomization filter based on the input reference
        image and held configuration parameters.
    """

    enabled: bool = False
    cuton: Annotated[float, Field(ge=0.0)] | None = None

    def calculate_phase_randomization_filter(
        self, ref_img_rfft: torch.Tensor
    ) -> torch.Tensor:
        """Helper function for phase randomization filter based on the reference image.

        Parameters
        ----------
        ref_img_rfft : torch.Tensor
            The image to phase randomization.
            This should be RFFT'd and unshifted
            (zero-frequency component at the top-left corner).
        """
        output_shape = ref_img_rfft.shape

        # Handle case where phase randomization filter is disabled
        if not self.enabled:
            return torch.ones(output_shape, dtype=torch.float32)

        # Fix for underlying shape bug in torch_fourier_filter
        output_shape = output_shape[:-1] + (2 * (output_shape[-1] - 1),)

        return phase_randomize(
            dft=ref_img_rfft,
            image_shape=output_shape,
            rfft=True,
            fftshift=False,
            cuton=self.cuton,
        )


class BandpassFilterConfig(BaseModel2DTM):
    """Configuration for the bandpass filter.

    Attributes
    ----------
    enabled : bool
        If True, apply a bandpass filter to correlation during template
        matching. Default is False.
    low_freq_cutoff : Optional[float]
        Low pass filter cutoff frequency. Default is None, which is no low
        pass filter.
    high_freq_cutoff : Optional[float]
        High pass filter cutoff frequency. Default is None, which is no high
        pass filter.
    falloff : Optional[float]
        Falloff factor for bandpass filter. Default is 0.0, which is no
        falloff.

    Methods
    -------
    from_spatial_resolution(low_resolution, high_resolution, pixel_size, **kwargs)
        Helper method to instantiate a bandpass filter from spatial resolutions and
        a pixel size.
    calculate_bandpass_filter(output_shape)
        Helper function for bandpass filter based on the desired output shape. This
        method returns a filter for a RFFT'd and unshifted (zero-frequency component
        at the top-left corner) image.
    """

    enabled: bool = False
    low_freq_cutoff: Annotated[float, Field(ge=0.0)] | None = None
    high_freq_cutoff: Annotated[float, Field(ge=0.0)] | None = None
    falloff: Annotated[float, Field(ge=0.0)] | None = None

    @classmethod
    def from_spatial_resolution(
        cls,
        low_resolution: float,
        high_resolution: float,
        pixel_size: float,
        **kwargs: dict[str, Any],
    ) -> "BandpassFilterConfig":
        """Helper method to instantiate a bandpass filter from spatial resolutions.

        Parameters
        ----------
        low_resolution : float
            Low resolution cutoff frequency in Angstroms.
        high_resolution : float
            High resolution cutoff frequency in Angstroms.
        pixel_size : float
            Pixel size in Angstroms.
        **kwargs
            Additional keyword arguments to pass to the constructor method.

        Returns
        -------
        BandpassFilterConfig
            Bandpass filter configuration object.
        """
        low_freq_cutoff = pixel_size / low_resolution
        high_freq_cutoff = pixel_size / high_resolution

        return cls(
            low_freq_cutoff=low_freq_cutoff,
            high_freq_cutoff=high_freq_cutoff,
            **kwargs,
        )

    def calculate_bandpass_filter(self, output_shape: tuple[int, ...]) -> torch.Tensor:
        """Helper function for bandpass filter based on the desired output shape.

        Note that the output will be in terms of an RFFT'd and unshifted (zero-frequency
        component at the top-left corner) image.

        Parameters
        ----------
        output_shape : tuple[int, ...]
            Desired output shape of the bandpass filter in Fourier space. This is the
            filter shape in Fourier space *not* real space (like in the
            torch_fourier_filter package).

        Returns
        -------
        torch.Tensor
            The bandpass filter for the desired output shape.
        """
        # Handle case where bandpass filter is disabled
        if not self.enabled:
            return torch.ones(output_shape, dtype=torch.float32)

        # Account for None values
        low = self.low_freq_cutoff if self.low_freq_cutoff is not None else 0.0
        high = self.high_freq_cutoff if self.high_freq_cutoff is not None else 1.0
        falloff = self.falloff if self.falloff is not None else 0.0

        # Convert to real-space shape for function call
        output_shape = output_shape[:-1] + (2 * (output_shape[-1] - 1),)

        return bandpass_filter(
            low=low,
            high=high,
            falloff=falloff,
            image_shape=output_shape,
            rfft=True,
            fftshift=False,
        )


class ArbitraryCurveFilterConfig(BaseModel2DTM):
    """Class holding frequency and amplitude values for arbitrary curve filter.

    Attributes
    ----------
    frequencies : list[float]
        List of spatial frequencies (in terms of Nyquist) for the corresponding
        amplitudes.
    amplitudes : list[float]
        List of amplitudes for the corresponding spatial frequencies.
    """

    enabled: bool = False
    frequencies: list[float] | None = None  # in terms of Nyquist frequency
    amplitudes: list[float] | None = None

    def calculate_arbitrary_curve_filter(
        self, output_shape: tuple[int, ...]
    ) -> torch.Tensor:
        """Calculates the curve filter for the desired output shape.

        Parameters
        ----------
        output_shape : tuple[int, ...]
            Desired output shape of the curve filter in Fourier space. This is the
            filter shape in Fourier space *not* real space (like in the
            torch_fourier_filter package).

        Returns
        -------
        torch.Tensor
            The curve filter for the desired output shape.
        """
        if not self.enabled:
            return torch.ones(output_shape, dtype=torch.float32)

        # Ensure that neither frequencies nor amplitudes are None
        if self.frequencies is None or self.amplitudes is None:
            raise ValueError(
                "When enabled, both 'frequencies' and 'amplitudes' must be provided."
            )

        # Convert to real-space shape for function call
        output_shape = output_shape[:-1] + (2 * (output_shape[-1] - 1),)

        freq_grid = fftfreq_grid(
            image_shape=output_shape,
            rfft=True,
            fftshift=False,
            norm=True,
        )

        frequencies = torch.tensor(self.frequencies)
        amplitudes = torch.tensor(self.amplitudes)
        filter_ndim = curve_1dim_to_ndim(
            frequency_1d=frequencies,
            values_1d=amplitudes,
            frequency_grid=freq_grid,
            fill_lower=1.0,  # Fill oob areas with ones (no scaling)
            fill_upper=1.0,
        )

        return filter_ndim


class RandomFourierDropoutConfig(BaseModel2DTM):
    """Configuration for random Fourier dropout (masking).

    NOTE: A manual random seed *must* be provided to ensure the post-processing stage
    knows which Fourier coefficients were dropped during template matching. You can
    choose a seed here randomly.

    Attributes
    ----------
    enabled : bool
        If True, apply random Fourier dropout to the input image and template
        projections. Default is False.
    dropout_fraction : float
        Fraction of Fourier coefficients to randomly set to zero. Must be between
        0 and 1.
    """

    enabled: bool = False
    dropout_fraction: Annotated[float, Field(ge=0.0, le=1.0)] = 0.1
    seed: int

    def calculate_dropout_mask(self, output_shape: tuple[int, ...]) -> torch.Tensor:
        """Calculates a random dropout mask for the desired output shape.

        Parameters
        ----------
        output_shape : tuple[int, ...]
            Desired output shape of the dropout mask (in terms of fourier-space shape).

        Returns
        -------
        torch.Tensor
            The dropout mask for the desired output shape.
        """
        if not self.enabled:
            return torch.ones(output_shape, dtype=torch.float32)

        gen = torch.Generator().manual_seed(self.seed)
        probs = torch.rand(size=output_shape, generator=gen)
        mask = probs > self.dropout_fraction

        return mask.float()


class PreprocessingFilters(BaseModel2DTM):
    """Configuration class for all preprocessing filters.

    Attributes
    ----------
    whitening_filter_config : WhiteningFilterConfig
        Configuration for the whitening filter.
    bandpass_filter_config : BandpassFilterConfig
        Configuration for the bandpass filter.
    phase_randomization_filter_config : PhaseRandomizationFilterConfig
        Configuration for the phase randomization filter.
    arbitrary_curve_filter_config : ArbitraryCurveFilterConfig
        Configuration for the arbitrary curve filter.

    Methods
    -------
    get_combined_filter(ref_img_rfft, output_shape, apply_random_dropout)
        Calculate and combine all Fourier filters into a single filter.
    get_combined_filter_stack(images_dft, output_shape)
        Combined filter for each image of a batch, each image as its own reference.
    """

    whitening_filter: WhiteningFilterConfig = WhiteningFilterConfig()
    bandpass_filter: BandpassFilterConfig = BandpassFilterConfig()
    phase_randomization_filter: PhaseRandomizationFilterConfig = (
        PhaseRandomizationFilterConfig()
    )
    arbitrary_curve_filter: ArbitraryCurveFilterConfig = ArbitraryCurveFilterConfig()
    random_fourier_dropout: RandomFourierDropoutConfig = RandomFourierDropoutConfig(
        seed=0
    )

    def get_combined_filter(
        self,
        ref_img_rfft: torch.Tensor,
        output_shape: tuple[int, ...],
        apply_random_dropout: bool = False,
        image_shape: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        """Combine all filters into a single filter.

        Parameters
        ----------
        ref_img_rfft : torch.Tensor
            Reference image to use for calculating the filters.
        output_shape : tuple[int, ...]
            Desired output shape of the combined filter in Fourier space. This is the
            filter shape in Fourier space *not* real space (like in the
            torch_fourier_filter package).
        apply_random_dropout : bool, optional
            Whether to include the random Fourier dropout mask in the combined filter.
            Pass ``True`` to include dropout (e.g. for the template side of
            match-template). Defaults to ``False``.
        image_shape : tuple[int, ...] | None, optional
            Real-space shape of the reference image, passed on to the whitening filter
            (see ``WhiteningFilterConfig.calculate_whitening_filter``). Defaults to
            ``None``, which assumes an even width.

        Returns
        -------
        torch.Tensor
            The combined filter for the desired output shape. The tensor will be on
            the same device as the reference image (`ref_img_rfft`).
        """
        # NOTE: Phase randomization filter is not currently enabled
        # pr_config = self.phase_randomization_filter
        wf_config = self.whitening_filter
        bf_config = self.bandpass_filter
        ac_config = self.arbitrary_curve_filter

        # Calculate each of the filters in turn
        device = ref_img_rfft.device
        whitening_filter_tensor = wf_config.calculate_whitening_filter(
            ref_img_rfft=ref_img_rfft,
            output_shape=output_shape,
            image_shape=image_shape,
        ).to(device)
        bandpass_filter_tensor = bf_config.calculate_bandpass_filter(
            output_shape=output_shape
        ).to(device)
        arbitrary_curve_filter_tensor = ac_config.calculate_arbitrary_curve_filter(
            output_shape=output_shape
        ).to(device)

        combined_filter = (
            whitening_filter_tensor
            * bandpass_filter_tensor
            * arbitrary_curve_filter_tensor
        )

        if apply_random_dropout:
            random_dropout_mask = self.random_fourier_dropout.calculate_dropout_mask(
                output_shape=output_shape
            ).to(device)
            combined_filter = combined_filter * random_dropout_mask

        return combined_filter

    def get_combined_filter_stack(
        self,
        images_dft: torch.Tensor,
        output_shape: tuple[int, ...],
        image_shape: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        """Combined filter for each image in a batch, using that image as reference.

        Parameters
        ----------
        images_dft : torch.Tensor
            Reference images (e.g. micrographs or particles) in Fourier space, with
            shape ``(N, H, W)``.
        output_shape : tuple[int, ...]
            Desired Fourier-space shape of each filter (see ``get_combined_filter``).
        image_shape : tuple[int, ...] | None, optional
            Real-space ``(H, W)`` shape of each image. Defaults to ``None``, which
            assumes an even width.

        Returns
        -------
        torch.Tensor
            The ``(N, *output_shape)`` stack of combined filters, on the same device as
            ``images_dft``.
        """
        num_images = images_dft.shape[0]
        filter_stack = torch.zeros(
            (num_images, *output_shape), device=images_dft.device
        )
        for i in range(num_images):
            filter_stack[i] = self.get_combined_filter(
                ref_img_rfft=images_dft[i],
                output_shape=output_shape,
                image_shape=image_shape,
            )
        return filter_stack
