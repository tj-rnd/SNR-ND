"""Per-slice residual metric definitions from the paper workflow."""

import numpy as np

def slice_metrics(source,output):
    """Existing metric definitions, evaluated on one complex slice only.

    Correlation = mean of absolute real/imaginary Pearson correlations.
    Moran = binary four-neighbor index of abs(complex source - output).
    All pixels; no ROI, smoothing or Fourier-support projection.
    """
    source=np.asarray(source,dtype=np.complex128)
    output=np.asarray(output,dtype=np.complex128)
    if source.shape!=output.shape or source.ndim!=2:
        raise ValueError('Residual metrics require matching 2D complex slices.')
    residual=source-output
    if not np.isfinite(residual).all() or not np.isfinite(output).all():
        return dict(correlation=None,moran=None)
    components=[]
    for a,b in [(output.real,residual.real),(output.imag,residual.imag)]:
        a=a-a.mean();b=b-b.mean()
        denominator=np.sqrt(np.sum(a*a)*np.sum(b*b))
        components.append(float(abs(np.clip(np.sum(a*b)/denominator,-1,1))) if denominator>0 else None)
    correlation=float(np.mean(components)) if all(v is not None for v in components) else None
    magnitude=abs(residual);h,w=magnitude.shape
    edges=h*(w-1)+(h-1)*w;z=magnitude-magnitude.mean();variance=np.sum(z*z)
    products=np.sum(z[:,:-1]*z[:,1:])+np.sum(z[:-1,:]*z[1:,:])
    moran=float(magnitude.size/edges*products/variance) if edges>0 and variance>0 else None
    return dict(correlation=correlation,moran=moran)


def summarize(values):
    valid = np.asarray([value for value in values if value is not None], dtype=float)
    return {
        'per_slice': values,
        'valid_slices': len(valid),
        'total_slices': len(values),
        'mean': float(valid.mean()) if len(valid) else None,
        'sd': float(valid.std(ddof=1)) if len(valid) > 1 else None,
    }


def volume_metrics(original, denoised, measured_mask=None):
    from pocs import acquired_residual

    if original.ndim != 3 or original.shape != denoised.shape:
        raise ValueError('Expected matching (z,y,x) volumes')
    if not np.iscomplexobj(original) or not np.iscomplexobj(denoised):
        raise ValueError('Expected complex volumes')
    original = original.astype(np.complex128)
    denoised = denoised.astype(np.complex128)
    if not np.isfinite(original).all() or not np.isfinite(denoised).all():
        raise ValueError('Volumes must be finite')
    if measured_mask is not None:
        if measured_mask.dtype != np.bool_ or measured_mask.shape != original.shape[:2]:
            raise ValueError('Expected a boolean measured mask with shape (z,y)')
        if not measured_mask.any():
            raise ValueError('Measured mask is empty')

    def aggregate(volume):
        rows = [slice_metrics(source, output) for source, output in zip(volume, denoised)]
        return {metric: summarize([row[metric] for row in rows]) for metric in ('correlation', 'moran')}

    full = aggregate(original)
    if measured_mask is None:
        return {'full': full}
    projected = full if measured_mask.all() else aggregate(
        denoised + acquired_residual(original - denoised, measured_mask)
    )
    return {'full': full, 'acquired_support': projected}
