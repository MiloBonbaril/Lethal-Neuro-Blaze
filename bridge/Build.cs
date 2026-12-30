using System;
using System.IO;
using System.Linq;
using Mono.Cecil;
using Mono.Cecil.Cil;
using static Mono.Cecil.Cil.OpCodes;

class Build {
    static ModuleDefinition game, bridge;
    static MethodReference Hook(string name) {
        return game.ImportReference(bridge.GetType("Bridge").Methods.Single(m=>m.Name==name));
    }
    static MethodDefinition Method(string type,string name) {
        return game.GetType(type).Methods.Single(m=>m.Name==name);
    }
    static void Main(string[] args) {
        Directory.SetCurrentDirectory(args[0]);
        const string file="Assembly-CSharp.dll";
        game=ModuleDefinition.ReadModule(file,new ReaderParameters {InMemory=true});
        bridge=ModuleDefinition.ReadModule("Bridge.dll");
        var frame=Method("World","FrameUpdate").Body;
        var il=frame.GetILProcessor();
        var first=frame.Instructions.First();
        il.InsertBefore(first,il.Create(Ldarg_0));
        il.InsertBefore(first,il.Create(Ldarg_0));
        il.InsertBefore(first,il.Create(Ldfld,game.GetType("World").Fields.Single(f=>f.Name=="entityList")));
        il.InsertBefore(first,il.Create(Call,Method("JOMBNFKIHIC","OIACPNLFAKK")));
        il.InsertBefore(first,il.Create(Call,Hook("Frame")));
        foreach(var ret in frame.Instructions.Where(i=>i.OpCode==Ret).ToArray()) {
            ret.OpCode=Call;
            ret.Operand=Hook("Release");
            il.InsertAfter(ret,il.Create(Ret));
        }
        var input=Method("LLHandlers.InputHandler","GetInput").Body;
        il=input.GetILProcessor();
        first=input.Instructions.First();
        foreach(var code in new[]{Ldarg_0,Ldarg_1,Ldarg_2}) il.InsertBefore(first,il.Create(code));
        il.InsertBefore(first,il.Create(Call,Hook("Input")));
        var fallback=il.Create(Pop);
        foreach(var op in new[]{il.Create(Dup),il.Create(Ldc_I4_M1),il.Create(Beq,fallback),il.Create(Ret),fallback})
            il.InsertBefore(first,op);
        var brain=Method("LLHandlers.AIHandler","UpdateAI").Body;
        il=brain.GetILProcessor();
        first=brain.Instructions.First();
        foreach(var op in new[]{il.Create(Call,Hook("Driving")),il.Create(Brfalse,first),il.Create(Ret)})
            il.InsertBefore(first,op);
        foreach(var body in new[]{
            Method("GameplayEntities.AbilityEntity","CheckSpecialBuffer"),
            Method("GameplayEntities.AbilityEntity","CheckSpecialBufferOnlyWithGrab"),
            Method("GameplayEntities.AbilityEntity","CheckParryBuffer"),
            Method("Abilities.SmashAbility","CheckActivation")}) {
            var test=body.Body.Instructions.Single(i=>i.Operand is MethodReference m && m.Name=="GDFJKGJCICD");
            test.OpCode=Call;
            test.Operand=Hook("Automatic");
        }
        var post=Method("PostScreen","ShowButtonsNow").Body;
        il=post.GetILProcessor();
        var last=post.Instructions.Last();
        if(last.OpCode!=Ret) throw new InvalidDataException();
        last.OpCode=Ldarg_0;
        il.Append(il.Create(Call,Hook("Results")));
        il.Append(il.Create(Ret));
        game.Write(file);
    }
}
