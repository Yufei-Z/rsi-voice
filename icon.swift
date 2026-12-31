import AppKit

let img = NSImage(size:NSSize(width:1024,height:1024))
img.lockFocus()
let tile = NSBezierPath(roundedRect:NSRect(x:80,y:80,width:864,height:864),xRadius:197,yRadius:197)
let shadow = NSShadow()
shadow.shadowBlurRadius=30
shadow.shadowOffset=NSSize(width:0,height:-15)
shadow.shadowColor = NSColor.black.withAlphaComponent(0.26)
NSGraphicsContext.saveGraphicsState()
shadow.set()
NSColor.black.setFill()
tile.fill()
NSGraphicsContext.restoreGraphicsState()
func rgb(_ r:CGFloat,_ g:CGFloat,_ b:CGFloat)->NSColor {
    return NSColor(srgbRed:r/255,green:g/255,blue:b/255,alpha:1)
}
NSGradient(colors:[rgb(12,33,65),rgb(18,83,129),rgb(33,183,176)])!.draw(in:tile,angle:48)
NSColor.white.withAlphaComponent(0.18).setStroke()
tile.lineWidth=4
tile.stroke()
for (i,h) in [134,294,504,344,185].enumerated() {
    let x = CGFloat(229+122*i)
    let r = NSRect(x:x,y:512-CGFloat(h)/2,width:78,height:CGFloat(h))
    let bar = NSBezierPath(roundedRect:r,xRadius:39,yRadius:39)
    NSGradient(starting:rgb(154,244,224),ending:.white)!.draw(in:bar,angle:90)
}
img.unlockFocus()
let bitmap = NSBitmapImageRep(data:img.tiffRepresentation!)!
try bitmap.representation(using:.png,properties:[:])!.write(to:URL(fileURLWithPath:CommandLine.arguments[1]))
