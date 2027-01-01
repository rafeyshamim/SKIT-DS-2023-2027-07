"""Small CT files for the tests, made in memory."""

import io
import zipfile

import numpy as np


def chest_volume(slices=40, size=64):
    """Body (soft tissue) with two air-filled lungs, in HU. Axes: z to the head, y to the back, x to the left."""
    y, x = np.mgrid[-1:1:size * 1j, -1:1:size * 1j]
    plane = np.full((size, size), -1000.0, dtype=np.float32)
    plane[(y / 0.8) ** 2 + (x / 0.9) ** 2 <= 1] = 40.0
    for side in (-1, 1):
        plane[(y / 0.5) ** 2 + ((x - side * 0.42) / 0.3) ** 2 <= 1] = -800.0
    volume = np.repeat(plane[None], slices, axis=0)
    volume[:3][volume[:3] == -800] = 40.0  # the lungs end inside the body
    volume[-3:][volume[-3:] == -800] = 40.0
    return volume


def dicom_bytes(plane_hu, z=0.0, spacing=(1.0, 1.0, 1.0), **tags):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = CTImageStorage, generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
    ds.Modality = "CT"
    ds.Rows, ds.Columns = plane_hu.shape
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit, ds.PixelRepresentation, ds.SamplesPerPixel = 15, 0, 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.SliceThickness, ds.PixelSpacing = spacing[0], list(spacing[1:])
    ds.ImagePositionPatient, ds.ImageOrientationPatient = [0.0, 0.0, float(z)], [1, 0, 0, 0, 1, 0]
    ds.RescaleSlope, ds.RescaleIntercept = 1.0, -1024.0
    ds.PixelData = np.round(plane_hu + 1024).astype(np.uint16).tobytes()
    for name, value in tags.items():
        setattr(ds, name, value)
    buffer = io.BytesIO()
    ds.save_as(buffer, enforce_file_format=True)
    return buffer.getvalue()


def zip_bytes(files):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as out:
        for name, content in files.items():
            out.writestr(name, content)
    return archive.getvalue()


def dicom_zip(volume_hu, folder="", spacing=(1.0, 1.0, 1.0), **tags):
    return zip_bytes({
        f"{folder}slice_{i:03d}.dcm": dicom_bytes(plane, i * spacing[0], spacing, **tags)
        for i, plane in enumerate(volume_hu)
    })


def nifti_bytes(volume_hu, spacing=(1.0, 1.0, 1.0)):
    """Writes the volume in the RAS axis order of NIfTI, gzip-compressed."""
    import gzip

    import nibabel as nib

    data = volume_hu.transpose(2, 1, 0)[::-1, ::-1, :].astype(np.int16)
    return gzip.compress(nib.Nifti1Image(data, np.diag([spacing[2], spacing[1], spacing[0], 1.0])).to_bytes())
