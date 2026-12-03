package org.ppriboo.yaneodo;

import android.graphics.Bitmap;
import android.graphics.Color;
import android.graphics.pdf.PdfRenderer;
import android.os.ParcelFileDescriptor;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;

/** Display a one-based page of the verified official booklet in the app. */
public final class TruckManualBridge {
    public static void render(String pdf, int number, String outputFile) throws IOException {
        try (ParcelFileDescriptor file = ParcelFileDescriptor.open(new File(pdf), ParcelFileDescriptor.MODE_READ_ONLY);
             PdfRenderer renderer = new PdfRenderer(file)) {
            if (number < 1 || number > renderer.getPageCount()) throw new IOException("page index");
            try (PdfRenderer.Page page = renderer.openPage(number - 1)) {
                float ratio = 1400f / Math.max(page.getWidth(), page.getHeight());
                Bitmap image = Bitmap.createBitmap(Math.round(page.getWidth() * ratio),
                    Math.round(page.getHeight() * ratio), Bitmap.Config.ARGB_8888);
                try (FileOutputStream out = new FileOutputStream(outputFile)) {
                    image.eraseColor(Color.WHITE);
                    page.render(image, null, null, PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY);
                    if (!image.compress(Bitmap.CompressFormat.PNG, 100, out)) throw new IOException("page export");
                } finally {
                    image.recycle();
                }
            }
        }
    }
}
