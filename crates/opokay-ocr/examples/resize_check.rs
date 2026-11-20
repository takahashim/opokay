//! Resizes PPM files as the Python does (for comparing with Pillow and OpenCV):
//! resize_check pil|cv IN.ppm W H OUT.ppm
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let img = opokay_ocr::image::Rgb::from_ppm(&std::fs::read(&a[2])?)?;
    let (w, h) = (a[3].parse()?, a[4].parse()?);
    let out = match a[1].as_str() {
        "pil" => opokay_ocr::image::resize_pil_bicubic(&img, w, h),
        _ => opokay_ocr::image::resize_cv_linear(&img, w, h),
    };
    std::fs::write(&a[5], out.to_ppm())?;
    Ok(())
}
