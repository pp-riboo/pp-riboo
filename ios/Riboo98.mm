#import <UIKit/UIKit.h>
#import <Security/Security.h>
#include <stdlib.h>
#include <string.h>

static NSDictionary *R98Query(const char *origin) {
    return @{(__bridge id)kSecClass:(__bridge id)kSecClassGenericPassword,
             (__bridge id)kSecAttrService:@"RIBOO.inspection98",
             (__bridge id)kSecAttrAccount:[NSString stringWithUTF8String:origin]};
}
extern "C" int R98Save(const char *origin,const char *value) {
    @autoreleasepool {
        NSDictionary *query=R98Query(origin);
        if (!value || !*value) {
            OSStatus rc=SecItemDelete((__bridge CFDictionaryRef)query);
            return rc==errSecSuccess || rc==errSecItemNotFound;
        }
        NSDictionary *attrs=@{(__bridge id)kSecValueData:[NSData dataWithBytes:value length:strlen(value)],
                              (__bridge id)kSecAttrAccessible:(__bridge id)kSecAttrAccessibleWhenUnlockedThisDeviceOnly};
        OSStatus status=SecItemUpdate((__bridge CFDictionaryRef)query,(__bridge CFDictionaryRef)attrs);
        if(status==errSecItemNotFound){
            NSMutableDictionary *entry=[NSMutableDictionary dictionaryWithDictionary:query];
            [entry addEntriesFromDictionary:attrs];
            status=SecItemAdd((__bridge CFDictionaryRef)entry,NULL);
        }
        return status==errSecSuccess;
    }
}
extern "C" int R98Load(const char *origin,unsigned char *dst,int capacity) {
    @autoreleasepool {
        NSMutableDictionary *q=[NSMutableDictionary dictionaryWithDictionary:R98Query(origin)];
        q[(__bridge id)kSecReturnData]=@YES;
        CFTypeRef result=NULL;
        if(SecItemCopyMatching((__bridge CFDictionaryRef)q,&result)!=errSecSuccess || !result)return 0;
        NSData *data=(__bridge NSData*)result;
        int count=data.length<=(NSUInteger)capacity?(int)data.length:0;
        if(count)memcpy(dst,data.bytes,count);
        CFRelease(result);
        return count;
    }
}
extern "C" void R98Free(void *ptr){free(ptr);}
extern "C" void *R98Page(const unsigned char *src,int len,int number,int *size){
    @autoreleasepool {
        *size=0;
        if(!src||len<1||number<1)return NULL;
        NSData *data=[NSData dataWithBytesNoCopy:(void*)src length:len freeWhenDone:NO];
        CGDataProviderRef provider=CGDataProviderCreateWithCFData((__bridge CFDataRef)data);
        if(!provider)return NULL;
        CGPDFDocumentRef pdf=CGPDFDocumentCreateWithProvider(provider);
        CGDataProviderRelease(provider);
        if(!pdf)return NULL;
        CGPDFPageRef page=CGPDFDocumentGetPage(pdf,number);
        if(!page){CGPDFDocumentRelease(pdf);return NULL;}
        CGRect rect=CGPDFPageGetBoxRect(page,kCGPDFCropBox);
        if(CGRectIsEmpty(rect)){CGPDFDocumentRelease(pdf);return NULL;}
        CGSize s=rect.size;
        if(CGPDFPageGetRotationAngle(page)%180)s=CGSizeMake(s.height,s.width);
        CGFloat scale=1600.0/MAX(s.width,s.height);
        CGRect out=CGRectMake(0,0,ceil(s.width*scale),ceil(s.height*scale));
        UIGraphicsImageRendererFormat *format=[UIGraphicsImageRendererFormat defaultFormat];
        format.scale=1;format.opaque=YES;
        UIGraphicsImageRenderer *renderer=[[UIGraphicsImageRenderer alloc] initWithSize:out.size format:format];
        NSData *png=[renderer PNGDataWithActions:^(UIGraphicsImageRendererContext *ctx){
            CGContextRef g=ctx.CGContext;
            CGContextSetRGBFillColor(g,1,1,1,1);CGContextFillRect(g,out);
            CGContextTranslateCTM(g,0,out.size.height);CGContextScaleCTM(g,1,-1);
            CGContextConcatCTM(g,CGPDFPageGetDrawingTransform(page,kCGPDFCropBox,out,0,true));
            CGContextDrawPDFPage(g,page);
        }];
        CGPDFDocumentRelease(pdf);
#if !__has_feature(objc_arc)
        [renderer release];
#endif
        if(!png.length||png.length>16000000)return NULL;
        void *buf=malloc(png.length);
        if(buf){memcpy(buf,png.bytes,png.length);*size=(int)png.length;}
        return buf;
    }
}
