package org.ppriboo.yaneodo;

import android.graphics.Bitmap;
import android.graphics.Color;
import android.graphics.pdf.PdfRenderer;
import android.os.ParcelFileDescriptor;
import java.io.File;
import java.io.ByteArrayOutputStream;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import android.util.LruCache;
import java.io.IOException;

/** Display a one-based page of the verified official booklet in the app. */
public final class TruckManualBridge {
    // One worker owns PdfRenderer. Repeated flips retain only two compressed pages
    // of the single SHA-verified 31146 manual, never the user's photographs.
    private static final ExecutorService worker = Executors.newSingleThreadExecutor();
    private static final LruCache<Integer, byte[]> pages = new LruCache<>(2);
    private static Future<byte[]> current;
    private static int ticket;

    public static synchronized int start(String pdf, int number) {
        if (current != null) current.cancel(false);
        current = worker.submit(() -> {
            byte[] png = pages.get(number);
            if (png == null) {
                png = render(pdf, number);
                pages.put(number, png);
            }
            return png;
        });
        return ++ticket;
    }

    public static synchronized byte[] poll(int id) {
        if (id != ticket || current == null) return new byte[0];
        if (!current.isDone()) return null;
        try {
            return current.get();
        } catch (Exception failure) {
            return new byte[0];
        } finally {
            current = null;
        }
    }

    private static byte[] render(String pdf, int number) throws IOException {
        try (ParcelFileDescriptor file = ParcelFileDescriptor.open(new File(pdf), ParcelFileDescriptor.MODE_READ_ONLY);
             PdfRenderer renderer = new PdfRenderer(file)) {
            if (number < 1 || number > renderer.getPageCount()) throw new IOException("page index");
            try (PdfRenderer.Page page = renderer.openPage(number - 1)) {
                float ratio = 1400f / Math.max(page.getWidth(), page.getHeight());
                Bitmap image = Bitmap.createBitmap(Math.round(page.getWidth() * ratio),
                    Math.round(page.getHeight() * ratio), Bitmap.Config.ARGB_8888);
                try (ByteArrayOutputStream out = new ByteArrayOutputStream()) {
                    image.eraseColor(Color.WHITE);
                    page.render(image, null, null, PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY);
                    if (!image.compress(Bitmap.CompressFormat.PNG, 100, out)) throw new IOException("page export");
                    return out.toByteArray();
                } finally {
                    image.recycle();
                }
            }
        }
    }
}
