package org.ppriboo.yaneodo;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import com.google.mlkit.vision.common.InputImage;
import com.google.mlkit.vision.text.TextRecognition;
import com.google.mlkit.vision.text.TextRecognizer;
import com.google.mlkit.vision.text.latin.TextRecognizerOptions;
import java.util.LinkedHashSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public final class BoxNumberReader {
    private static final Pattern NUMBER=Pattern.compile("(?<![0-9])[0-9]{4,7}(?![0-9])");
    private static int generation;
    private static String result;

    public static synchronized int start(byte[] jpeg) {
        final int ticket=++generation;
        result=null;
        final Bitmap image=BitmapFactory.decodeByteArray(jpeg,0,jpeg.length);
        if(image==null){result="";return ticket;}
        final TextRecognizer reader=TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS);
        reader.process(InputImage.fromBitmap(image,0)).addOnSuccessListener(text -> {
            LinkedHashSet<String> numbers=new LinkedHashSet<>();
            Matcher m=NUMBER.matcher(text.getText());
            while(m.find() && numbers.size()<32)numbers.add(m.group());
            finish(ticket,android.text.TextUtils.join(" ",numbers));
        }).addOnFailureListener(error -> finish(ticket,"")).addOnCompleteListener(task -> {
            reader.close();image.recycle();
        });
        return ticket;
    }
    private static synchronized void finish(int ticket,String numbers){
        if(generation==ticket)result=numbers;
    }
    public static synchronized String poll(int ticket){return ticket==generation?result:"";}
}
