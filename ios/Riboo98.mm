#import <UIKit/UIKit.h>
#import <PhotosUI/PhotosUI.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#import <Vision/Vision.h>
#import <Security/Security.h>
#include <stdlib.h>
#include <string.h>

extern "C" void UnitySendMessage(const char *obj, const char *method, const char *msg);
extern "C" UIViewController *UnityGetGLViewController(void);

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

// --- iOS PHPickerViewController photo picker (v99) ---

static int gR98NextTicket = 0;
static int gR98ActiveTicket = 0;
static int gR98PendingTicket = 0;
static NSData *gR98PendingData = nil;

static NSData *R98NormalizeImage(UIImage *image, CGFloat maxSide, BOOL preferPng) {
    if (!image || image.size.width <= 0 || image.size.height <= 0) return nil;
    CGFloat w = image.size.width;
    CGFloat h = image.size.height;
    CGFloat longest = MAX(w, h);
    CGFloat scale = (longest > maxSide) ? (maxSide / longest) : 1.0;
    CGFloat tw = MAX(1.0, floor(w * scale));
    CGFloat th = MAX(1.0, floor(h * scale));
    if (tw > maxSide) tw = maxSide;
    if (th > maxSide) th = maxSide;
    UIGraphicsImageRendererFormat *fmt = [UIGraphicsImageRendererFormat defaultFormat];
    fmt.scale = 1.0;
    fmt.opaque = YES;
    UIGraphicsImageRenderer *renderer = [[UIGraphicsImageRenderer alloc] initWithSize:CGSizeMake(tw, th) format:fmt];
    UIImage *normalized = [renderer imageWithActions:^(UIGraphicsImageRendererContext *ctx) {
        [[UIColor whiteColor] setFill];
        [ctx fillRect:CGRectMake(0, 0, tw, th)];
        [image drawInRect:CGRectMake(0, 0, tw, th)];
    }];
    if (preferPng) {
        NSData *png = UIImagePNGRepresentation(normalized);
        if (png.length >= 16 && png.length <= 5500000) return png;
    }
    NSData *jpeg = UIImageJPEGRepresentation(normalized, 0.92f);
    if (jpeg.length > 5500000) {
        jpeg = UIImageJPEGRepresentation(normalized, 0.78f);
    }
    return jpeg;
}

@interface R98PhotoPicker : NSObject <PHPickerViewControllerDelegate, UIAdaptivePresentationControllerDelegate>
@property (nonatomic, assign) int ticket;
@property (nonatomic, copy) NSString *gameObject;
@property (nonatomic, copy) NSString *method;
@property (nonatomic, copy) NSString *destPath;
@property (nonatomic, assign) BOOL finished;
@end

static R98PhotoPicker *gR98CurrentPicker = nil;

@implementation R98PhotoPicker

- (void)sendCancel {
    if (self.finished) return;
    self.finished = YES;
    NSString *obj = self.gameObject;
    NSString *meth = self.method;
    NSString *payload = self.destPath ? @"" : [NSString stringWithFormat:@"%d/cancel", self.ticket];
    if (gR98CurrentPicker == self) gR98CurrentPicker = nil;
    if (obj.length && meth.length) {
        UnitySendMessage(obj.UTF8String, meth.UTF8String, payload.UTF8String);
    }
}

- (void)sendError {
    if (self.finished) return;
    self.finished = YES;
    NSString *obj = self.gameObject;
    NSString *meth = self.method;
    NSString *payload = self.destPath ? @"ERROR" : [NSString stringWithFormat:@"%d/error", self.ticket];
    if (gR98CurrentPicker == self) gR98CurrentPicker = nil;
    if (obj.length && meth.length) {
        UnitySendMessage(obj.UTF8String, meth.UTF8String, payload.UTF8String);
    }
}

- (void)handleImage:(UIImage *)image {
    BOOL isFileMode = (self.destPath != nil);
    CGFloat maxSide = isFileMode ? 1600.0 : 1080.0;
    NSData *encoded = R98NormalizeImage(image, maxSide, !isFileMode);
    dispatch_async(dispatch_get_main_queue(), ^{
        if (self.finished) return;
        if (!encoded || encoded.length < 16 || encoded.length > 6000000) {
            [self sendError];
            return;
        }
        if (self.destPath) {
            NSError *writeErr = nil;
            BOOL ok = [encoded writeToFile:self.destPath options:NSDataWritingAtomic error:&writeErr];
            self.finished = YES;
            NSString *obj = self.gameObject;
            NSString *meth = self.method;
            NSString *payload = ok ? self.destPath : @"ERROR";
            if (gR98CurrentPicker == self) gR98CurrentPicker = nil;
            if (obj.length && meth.length) {
                UnitySendMessage(obj.UTF8String, meth.UTF8String, payload.UTF8String);
            }
            return;
        }
        if (gR98ActiveTicket != self.ticket) {
            self.finished = YES;
            if (gR98CurrentPicker == self) gR98CurrentPicker = nil;
            return;
        }
        gR98PendingTicket = self.ticket;
        gR98PendingData = encoded;
        self.finished = YES;
        NSString *obj = self.gameObject;
        NSString *meth = self.method;
        NSString *payload = [NSString stringWithFormat:@"%d/ready", self.ticket];
        if (gR98CurrentPicker == self) gR98CurrentPicker = nil;
        if (obj.length && meth.length) {
            UnitySendMessage(obj.UTF8String, meth.UTF8String, payload.UTF8String);
        }
    });
}

- (void)picker:(PHPickerViewController *)picker didFinishPicking:(NSArray<PHPickerResult *> *)results {
    [picker dismissViewControllerAnimated:YES completion:nil];
    if (self.finished) return;
    if (results.count == 0) {
        [self sendCancel];
        return;
    }
    NSItemProvider *provider = results.firstObject.itemProvider;
    if ([provider canLoadObjectOfClass:[UIImage class]]) {
        [provider loadObjectOfClass:[UIImage class] completionHandler:^(__kindof id<NSItemProviderReading> object, NSError *error) {
            UIImage *img = [object isKindOfClass:[UIImage class]] ? (UIImage *)object : nil;
            if (error || !img) {
                dispatch_async(dispatch_get_main_queue(), ^{ [self sendError]; });
                return;
            }
            [self handleImage:img];
        }];
    } else if ([provider hasItemConformingToTypeIdentifier:UTTypeImage.identifier]) {
        [provider loadDataRepresentationForTypeIdentifier:UTTypeImage.identifier completionHandler:^(NSData *data, NSError *error) {
            UIImage *img = (!error && data.length > 0) ? [UIImage imageWithData:data] : nil;
            if (!img) {
                dispatch_async(dispatch_get_main_queue(), ^{ [self sendError]; });
                return;
            }
            [self handleImage:img];
        }];
    } else {
        [self sendError];
    }
}

- (void)presentationControllerDidDismiss:(UIPresentationController *)presentationController {
    [self sendCancel];
}

@end

static UIViewController *R98TopViewController(void) {
    UIViewController *root = UnityGetGLViewController();
    while (root.presentedViewController && !root.presentedViewController.isBeingDismissed) {
        root = root.presentedViewController;
    }
    return root;
}

static int R98PresentPicker(const char *gameObject, const char *method, const char *destPath) {
    if (!gameObject || !*gameObject || !method || !*method) return 0;
    UIViewController *host = R98TopViewController();
    if (!host) return 0;
    int ticket = ++gR98NextTicket;
    if (ticket <= 0) { gR98NextTicket = 1; ticket = 1; }
    if (!destPath) {
        gR98ActiveTicket = ticket;
        gR98PendingTicket = 0;
        gR98PendingData = nil;
    }
    R98PhotoPicker *delegate = [[R98PhotoPicker alloc] init];
    delegate.ticket = ticket;
    delegate.gameObject = [NSString stringWithUTF8String:gameObject];
    delegate.method = [NSString stringWithUTF8String:method];
    delegate.destPath = (destPath && *destPath) ? [NSString stringWithUTF8String:destPath] : nil;
    gR98CurrentPicker = delegate;

    PHPickerConfiguration *config = [[PHPickerConfiguration alloc] init];
    config.selectionLimit = 1;
    config.filter = [PHPickerFilter imagesFilter];
    PHPickerViewController *vc = [[PHPickerViewController alloc] initWithConfiguration:config];
    vc.delegate = delegate;
    vc.presentationController.delegate = delegate;
    [host presentViewController:vc animated:YES completion:nil];
    return ticket;
}

extern "C" int R98PickStart(const char *gameObject, const char *method) {
    @autoreleasepool {
        return R98PresentPicker(gameObject, method, NULL);
    }
}

extern "C" void *R98PickTake(int ticket, int *size) {
    @autoreleasepool {
        *size = 0;
        if (ticket <= 0 || gR98PendingTicket != ticket || !gR98PendingData.length) return NULL;
        NSData *data = gR98PendingData;
        gR98PendingData = nil;
        gR98PendingTicket = 0;
        void *buf = malloc(data.length);
        if (!buf) return NULL;
        memcpy(buf, data.bytes, data.length);
        *size = (int)data.length;
        return buf;
    }
}

extern "C" void R98PickClear(int ticket) {
    @autoreleasepool {
        if (gR98ActiveTicket == ticket) gR98ActiveTicket = 0;
        if (gR98PendingTicket == ticket) {
            gR98PendingTicket = 0;
            gR98PendingData = nil;
        }
    }
}

extern "C" int R98PickFile(const char *gameObject, const char *method, const char *destPath) {
    @autoreleasepool {
        if (!destPath || !*destPath) return 0;
        return R98PresentPicker(gameObject, method, destPath) != 0 ? 1 : 0;
    }
}

// --- iOS Vision OCR for Lego box product number lookup (v99) ---

extern "C" int R98OcrDigits(const unsigned char *src, int len, unsigned char *dst, int capacity) {
    @autoreleasepool {
        if (!src || len < 16 || !dst || capacity < 2) return 0;
        NSData *data = [NSData dataWithBytesNoCopy:(void *)src length:len freeWhenDone:NO];
        VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithData:data options:@{}];
        NSMutableOrderedSet<NSString *> *tokens = [NSMutableOrderedSet orderedSet];
        VNRecognizeTextRequest *req = [[VNRecognizeTextRequest alloc] initWithCompletionHandler:^(VNRequest *request, NSError *error) {
            if (error) return;
            NSRegularExpression *rx = [NSRegularExpression regularExpressionWithPattern:@"\\d{4,6}" options:0 error:nil];
            for (VNRecognizedTextObservation *obs in request.results) {
                for (VNRecognizedText *cand in [obs topCandidates:2]) {
                    NSString *txt = cand.string ?: @"";
                    NSArray<NSTextCheckingResult *> *matches = [rx matchesInString:txt options:0 range:NSMakeRange(0, txt.length)];
                    for (NSTextCheckingResult *m in matches) {
                        [tokens addObject:[txt substringWithRange:m.range]];
                    }
                }
            }
        }];
        req.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
        req.usesLanguageCorrection = NO;
        NSError *performErr = nil;
        if (![handler performRequests:@[req] error:&performErr] || performErr) return 0;
        if (tokens.count == 0) return 0;
        NSString *joined = [[tokens array] componentsJoinedByString:@" "];
        NSData *utf8 = [joined dataUsingEncoding:NSUTF8StringEncoding];
        int count = (int)MIN((NSUInteger)(capacity - 1), utf8.length);
        if (count > 0) memcpy(dst, utf8.bytes, count);
        return count;
    }
}
